"""Track B: Post-Activation BatchNorm Neural Receiver with explicit pilot features & AGC.

Key design properties:
- Post-activation residual blocks (Conv -> BN -> ReLU, linear skip path) allow 100% of
  BatchNorm2d layers to fold into Conv2d at eval time via `fuse_conv_bn_eval`.
- 3 static pilot channels (pilots.real, pilots.imag, pilot_mask) expand input channels
  from 5 to 8 (Tensor Core aligned, zero extra conv cost) and eliminate OOD delay-spread
  collapse caused by spatial LayerNorm memorizing pilot positions.
- Per-sample AGC (`y * rsqrt(1 + no)`) + `log10(no)` in FP32; FP16 NHWC conv stack;
  FP32 output LLRs for exact BCE loss and LDPC5GDecoder compatibility.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


def extract_pilot_feats(
    resource_grid,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Extract static [1, 3, H, W] pilot tensor (real, imag, mask) from a Sionna ResourceGrid."""
    from sionna.phy.ofdm import ResourceGridMapper

    target_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    rg_mapper = ResourceGridMapper(resource_grid)
    with torch.no_grad():
        zero_data = torch.zeros(
            1, 1, 1, resource_grid.num_data_symbols,
            dtype=torch.complex64,
            device=target_device,
        )
        pilots_rg = rg_mapper(zero_data)[0, 0, 0]  # [H, W]
        pilot_feats = torch.stack(
            [
                pilots_rg.real,
                pilots_rg.imag,
                (pilots_rg.abs() > 0).float(),
            ],
            dim=0,
        ).unsqueeze(0).contiguous()  # [1, 3, H, W]
    return pilot_feats


class PostActBNBlock(nn.Module):
    """Post-activation residual block whose BatchNorm2d layers fold 100% into Conv2d."""

    def __init__(self, channels: int):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.relu(self.bn1(self.c1(x)))
        z = self.bn2(self.c2(z))
        return z + x


class PostActBNReceiver(nn.Module):
    """5G NR OFDM neural receiver with AGC, explicit pilot features, and foldable BN."""

    def __init__(
        self,
        channels: int,
        num_bits_per_symbol: int,
        pilot_feats: Optional[torch.Tensor] = None,
        num_ofdm_symbols: int = 14,
        fft_size: int = 128,
        num_blocks: int = 4,
        use_amp: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.num_bits_per_symbol = num_bits_per_symbol
        self.use_amp = use_amp
        self.channels_last = False

        if pilot_feats is None:
            pilot_feats = torch.zeros(1, 3, num_ofdm_symbols, fft_size, dtype=torch.float32)
        if pilot_feats.ndim != 4 or pilot_feats.shape[1] != 3:
            raise ValueError(f"Expected pilot_feats shape [1, 3, H, W], got {tuple(pilot_feats.shape)}")
        self.register_buffer("pilot_feats", pilot_feats.clone().contiguous())

        # 5 signal/noise channels + 3 pilot channels = 8 (Tensor Core aligned)
        self.in_conv = nn.Conv2d(8, channels, kernel_size=3, padding=1)
        self.in_bn = nn.BatchNorm2d(channels)
        self.blocks = nn.Sequential(*[PostActBNBlock(channels) for _ in range(num_blocks)])
        self.out_conv = nn.Conv2d(channels, num_bits_per_symbol, kernel_size=3, padding=1)

    def forward(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        b = y.shape[0]
        # Per-sample AGC + log10(no) in FP32 without complex multiplication
        no_f32 = no.float().reshape(b, 1, 1, 1)
        scale = torch.rsqrt(1.0 + no_f32)
        y_r = y.real * scale
        y_i = y.imag * scale
        no_grid = torch.log10(no_f32).expand(b, 1, y.shape[2], y.shape[3])

        target_dtype = self.in_conv.weight.dtype
        z = torch.cat(
            [
                y_r[:, 0:1].to(target_dtype),
                y_r[:, 1:2].to(target_dtype),
                y_i[:, 0:1].to(target_dtype),
                y_i[:, 1:2].to(target_dtype),
                no_grid.to(target_dtype),
                self.pilot_feats.to(target_dtype).expand(b, -1, -1, -1),
            ],
            dim=1,
        )
        if self.channels_last:
            z = z.to(memory_format=torch.channels_last)

        amp_enabled = self.training and self.use_amp and z.is_cuda
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            z = F.relu(self.in_bn(self.in_conv(z)))
            z = self.out_conv(self.blocks(z))

        # Always return FP32 LLRs for exact BCE loss and LDPC5GDecoder compatibility
        return z.permute(0, 2, 3, 1).float()


def fold_postact_bn(
    model: PostActBNReceiver,
    to_fp16: bool = True,
    channels_last: bool = True,
) -> PostActBNReceiver:
    """Fold all BatchNorm2d layers into Conv2d and optionally convert to FP16 NHWC."""
    m = copy.deepcopy(model).eval()
    m.use_amp = False
    if isinstance(m.in_bn, nn.BatchNorm2d):
        m.in_conv = fuse_conv_bn_eval(m.in_conv, m.in_bn)
        m.in_bn = nn.Identity()
    for blk in m.blocks:
        if isinstance(blk.bn1, nn.BatchNorm2d):
            blk.c1 = fuse_conv_bn_eval(blk.c1, blk.bn1)
            blk.bn1 = nn.Identity()
        if isinstance(blk.bn2, nn.BatchNorm2d):
            blk.c2 = fuse_conv_bn_eval(blk.c2, blk.bn2)
            blk.bn2 = nn.Identity()
    if to_fp16:
        m = m.half()
    if channels_last:
        m = m.to(memory_format=torch.channels_last)
        m.channels_last = True
    return m
