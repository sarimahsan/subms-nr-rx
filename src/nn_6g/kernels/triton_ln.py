"""Track A: 2-pass tiled Triton kernels for full-tensor [C, H, W] LayerNorm + ReLU.

Stock `nn.LayerNorm([128, 14, 128])` normalizes 229,376 elements per sample with only
`B` thread blocks, starving Tesla T4's 40 SMs. These 2-pass kernels tile each sample
into `TILES x BLOCK` blocks (e.g., `224 x 1024`) and fuse:
  1. `ln_relu_nhwc_op`: 2-pass LayerNorm + ReLU in FP16 or FP32 NHWC.
  2. `add_ln_relu_nhwc_op`: ResidualAdd + 2-pass LayerNorm + ReLU in FP16 or FP32 NHWC.
  3. `prep_input_nhwc_op`: Complex input unpacking + log10(no) directly into FP16 NHWC.

Supports both untuned (`autotune=False`, fixed `BLOCK=1024, num_warps=8`) and per-GPU
autotuned (`autotune=True`) execution for cross-GPU generality studies (T4 / L4 / A100).
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


if TRITON_AVAILABLE:

    @triton.jit
    def ln_stats_pass1(x_ptr, sum_ptr, sq_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(sum_ptr + b * tl.num_programs(1) + tile, tl.sum(x, axis=0))
        tl.store(sq_ptr + b * tl.num_programs(1) + tile, tl.sum(x * x, axis=0))

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4),
            triton.Config({}, num_warps=8),
            triton.Config({}, num_warps=16),
        ],
        key=["N", "BLOCK"],
    )
    @triton.jit
    def ln_stats_pass1_tuned(x_ptr, sum_ptr, sq_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(sum_ptr + b * tl.num_programs(1) + tile, tl.sum(x, axis=0))
        tl.store(sq_ptr + b * tl.num_programs(1) + tile, tl.sum(x * x, axis=0))

    @triton.jit
    def ln_add_stats_pass1(
        z_ptr, res_ptr, out_res_ptr, sum_ptr, sq_ptr,
        N: tl.constexpr, BLOCK: tl.constexpr, OUT_FP16: tl.constexpr,
    ):
        """Fuses residual add (`out_res = z + res`) with LayerNorm Pass-1 partial sums."""
        b = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        base = b * N + offs
        z = tl.load(z_ptr + base, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        s = z + r
        out_val = s.to(tl.float16) if OUT_FP16 else s
        tl.store(out_res_ptr + base, out_val, mask=mask)
        tl.store(sum_ptr + b * tl.num_programs(1) + tile, tl.sum(s, axis=0))
        tl.store(sq_ptr + b * tl.num_programs(1) + tile, tl.sum(s * s, axis=0))

    @triton.jit
    def ln_norm_relu_pass2_fused(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        sum_ptr,
        sq_ptr,
        eps,
        N: tl.constexpr,
        TILES: tl.constexpr,
        TILES_PAD: tl.constexpr,
        BLOCK: tl.constexpr,
        OUT_FP16: tl.constexpr,
    ):
        """Reduces partial sums in registers and writes affine-normalized ReLU output."""
        b = tl.program_id(0)
        tile = tl.program_id(1)

        t_offs = tl.arange(0, TILES_PAD)
        t_mask = t_offs < TILES
        p_sum = tl.load(sum_ptr + b * TILES + t_offs, mask=t_mask, other=0.0)
        p_sq = tl.load(sq_ptr + b * TILES + t_offs, mask=t_mask, other=0.0)
        mean = tl.sum(p_sum, axis=0) / N
        var = (tl.sum(p_sq, axis=0) / N) - mean * mean
        rstd = tl.rsqrt(tl.maximum(var, 0.0) + eps)

        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.maximum((x - mean) * rstd * w + bias, 0.0)
        out_val = y.to(tl.float16) if OUT_FP16 else y
        tl.store(y_ptr + b * N + offs, out_val, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4),
            triton.Config({}, num_warps=8),
            triton.Config({}, num_warps=16),
        ],
        key=["N", "BLOCK", "OUT_FP16"],
    )
    @triton.jit
    def ln_norm_relu_pass2_fused_tuned(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        sum_ptr,
        sq_ptr,
        eps,
        N: tl.constexpr,
        TILES: tl.constexpr,
        TILES_PAD: tl.constexpr,
        BLOCK: tl.constexpr,
        OUT_FP16: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)

        t_offs = tl.arange(0, TILES_PAD)
        t_mask = t_offs < TILES
        p_sum = tl.load(sum_ptr + b * TILES + t_offs, mask=t_mask, other=0.0)
        p_sq = tl.load(sq_ptr + b * TILES + t_offs, mask=t_mask, other=0.0)
        mean = tl.sum(p_sum, axis=0) / N
        var = (tl.sum(p_sq, axis=0) / N) - mean * mean
        rstd = tl.rsqrt(tl.maximum(var, 0.0) + eps)

        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.maximum((x - mean) * rstd * w + bias, 0.0)
        out_val = y.to(tl.float16) if OUT_FP16 else y
        tl.store(y_ptr + b * N + offs, out_val, mask=mask)


@torch.library.custom_op("rx_ops::ln_relu_nhwc", mutates_args=())
def ln_relu_nhwc_op(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float, autotune: bool = False
) -> torch.Tensor:
    if not TRITON_AVAILABLE or not x.is_cuda:
        raise RuntimeError("rx_ops::ln_relu_nhwc requires CUDA + Triton.")
    B = x.shape[0]
    N = x[0].numel()
    BLOCK = 1024
    TILES = (N + BLOCK - 1) // BLOCK
    TILES_PAD = _next_pow2(TILES)
    out_fp16 = x.dtype == torch.float16

    p_sum = torch.empty((B, TILES), device=x.device, dtype=torch.float32)
    p_sq = torch.empty((B, TILES), device=x.device, dtype=torch.float32)
    y_out = torch.empty_like(x)

    if autotune:
        ln_stats_pass1_tuned[(B, TILES)](x, p_sum, p_sq, N=N, BLOCK=BLOCK)
        ln_norm_relu_pass2_fused_tuned[(B, TILES)](
            x, w, b, y_out, p_sum, p_sq, eps,
            N=N, TILES=TILES, TILES_PAD=TILES_PAD, BLOCK=BLOCK, OUT_FP16=out_fp16,
        )
    else:
        ln_stats_pass1[(B, TILES)](x, p_sum, p_sq, N=N, BLOCK=BLOCK, num_warps=8)
        ln_norm_relu_pass2_fused[(B, TILES)](
            x, w, b, y_out, p_sum, p_sq, eps,
            N=N, TILES=TILES, TILES_PAD=TILES_PAD, BLOCK=BLOCK, OUT_FP16=out_fp16, num_warps=8,
        )
    return y_out


@ln_relu_nhwc_op.register_fake
def _(x, w, b, eps, autotune=False):
    return torch.empty_like(x)


@torch.library.custom_op("rx_ops::add_ln_relu_nhwc", mutates_args=())
def add_ln_relu_nhwc_op(
    z: torch.Tensor, res: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if not TRITON_AVAILABLE or not z.is_cuda:
        raise RuntimeError("rx_ops::add_ln_relu_nhwc requires CUDA + Triton.")
    B = z.shape[0]
    N = z[0].numel()
    BLOCK = 1024
    TILES = (N + BLOCK - 1) // BLOCK
    TILES_PAD = _next_pow2(TILES)
    out_fp16 = z.dtype == torch.float16

    p_sum = torch.empty((B, TILES), device=z.device, dtype=torch.float32)
    p_sq = torch.empty((B, TILES), device=z.device, dtype=torch.float32)
    res_out = torch.empty_like(z)
    act_out = torch.empty_like(z)

    ln_add_stats_pass1[(B, TILES)](
        z, res, res_out, p_sum, p_sq, N=N, BLOCK=BLOCK, OUT_FP16=out_fp16, num_warps=8
    )
    ln_norm_relu_pass2_fused[(B, TILES)](
        res_out, w, b, act_out, p_sum, p_sq, eps,
        N=N, TILES=TILES, TILES_PAD=TILES_PAD, BLOCK=BLOCK, OUT_FP16=out_fp16, num_warps=8,
    )
    return res_out, act_out


@add_ln_relu_nhwc_op.register_fake
def _(z, res, w, b, eps):
    return torch.empty_like(z), torch.empty_like(z)


def prep_input_nhwc_op(y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
    """Pack complex received grid `y [B, 2, H, W]` and `log10(no)` into FP16 NHWC `[B, 5, H, W]`."""
    b, _, h, w = y.shape
    no_grid = torch.log10(no.float()).half().reshape(b, 1, 1, 1).expand(b, 1, h, w)
    z = torch.cat(
        [
            y.real[:, 0:1].half(),
            y.real[:, 1:2].half(),
            y.imag[:, 0:1].half(),
            y.imag[:, 1:2].half(),
            no_grid,
        ],
        dim=1,
    )
    return z.to(memory_format=torch.channels_last)


class TritonLNReLU(nn.Module):
    """Drop-in NHWC replacement for `F.relu(nn.LayerNorm([C, H, W])(x))` (FP16 or FP32)."""

    def __init__(self, ln: nn.LayerNorm, autotune: bool = False):
        super().__init__()
        w = ln.weight.detach().unsqueeze(0).to(memory_format=torch.channels_last).contiguous()
        b = ln.bias.detach().unsqueeze(0).to(memory_format=torch.channels_last).contiguous()
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)
        self.eps = float(ln.eps)
        self.autotune = autotune

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ln_relu_nhwc_op(x, self.weight, self.bias, self.eps, self.autotune)


class FusedAddTritonLNReLU(nn.Module):
    """Drop-in NHWC replacement for `(res := z + res, F.relu(ln(res)))` (FP16 or FP32)."""

    def __init__(self, ln: nn.LayerNorm):
        super().__init__()
        w = ln.weight.detach().unsqueeze(0).to(memory_format=torch.channels_last).contiguous()
        b = ln.bias.detach().unsqueeze(0).to(memory_format=torch.channels_last).contiguous()
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)
        self.eps = float(ln.eps)

    def forward(self, z: torch.Tensor, res: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return add_ln_relu_nhwc_op(z, res, self.weight, self.bias, self.eps)
