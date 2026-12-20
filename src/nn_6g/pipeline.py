"""Unified GPU receiver pipeline: Neural RX + Static GPU Demapper + LDPC5GDecoder.

Sionna's `ResourceGridDemapper.call` lazily invokes `torch.from_numpy` inside
`effective_subcarrier_ind`, triggering a TorchDynamo guard AssertionError under
`torch.inference_mode()`. Pre-extracting static GPU gather indices (`DEMAP_IDX`)
once eliminates CPU/NumPy calls and enables bit-exact, full-graph `torch.compile`
execution with `mode="reduce-overhead"`.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def extract_demap_indices(
    resource_grid,
    stream_manager,
    num_bits_per_symbol: int = 2,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Pre-compute bit-exact 1D GPU gather indices matching Sionna's ResourceGridDemapper."""
    from sionna.phy.ofdm import ResourceGridDemapper

    target_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    rg_demap = ResourceGridDemapper(resource_grid, stream_manager)
    num_sym = resource_grid.num_ofdm_symbols
    fft_size = resource_grid.fft_size
    grid_elems = num_sym * fft_size * num_bits_per_symbol

    with torch.no_grad():
        probe = torch.arange(grid_elems, device=target_device, dtype=torch.float32).reshape(
            1, 1, 1, num_sym, fft_size, num_bits_per_symbol
        )
        demap_idx = rg_demap(probe).reshape(-1).long().contiguous()
    return demap_idx


class UnifiedChain(nn.Module):
    """End-to-end GPU chain: `rx(y, no)` -> static `index_select` demap -> `LDPC5GDecoder`."""

    def __init__(self, rx: nn.Module, demap_idx: torch.Tensor, decoder: nn.Module, codeword_len: int):
        super().__init__()
        self.rx = rx
        self.decoder = decoder
        self.codeword_len = codeword_len
        self.register_buffer("demap_idx", demap_idx.long().contiguous())

    def forward(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        llr = self.rx(y, no)  # [B, H, W, num_bits_per_symbol] FP32
        llr = llr.reshape(y.shape[0], -1).index_select(1, self.demap_idx)
        llr = llr.reshape(y.shape[0], 1, 1, self.codeword_len)
        return self.decoder(llr)
