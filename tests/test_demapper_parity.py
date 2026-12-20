"""Bit-exact parity test for static GPU DEMAP_IDX vs Sionna's ResourceGridDemapper."""

import pytest
import torch

sionna = pytest.importorskip("sionna")


def test_static_demap_idx_bit_exact():
    from sionna.phy.ofdm import ResourceGridDemapper
    from sionna.phy.utils import insert_dims

    from nn_6g.config import SimConfig, build_sionna_components
    from nn_6g.pipeline import extract_demap_indices

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SimConfig()
    comps = build_sionna_components(cfg)
    rg = comps["resource_grid"]
    sm = comps["stream_manager"]
    n = comps["n"]

    demap_idx = extract_demap_indices(rg, sm, cfg.num_bits_per_symbol, device=device)
    rg_demap = ResourceGridDemapper(rg, sm)

    with torch.no_grad():
        llr = torch.randn(4, cfg.num_ofdm_symbols, cfg.fft_size, cfg.num_bits_per_symbol, device=device)
        ref = rg_demap(insert_dims(llr, 2, 1)).reshape(4, 1, 1, n)
        fast = llr.reshape(4, -1).index_select(1, demap_idx).reshape(4, 1, 1, n)

    assert torch.equal(ref, fast), "Static DEMAP_IDX output is not bit-exact with ResourceGridDemapper!"
