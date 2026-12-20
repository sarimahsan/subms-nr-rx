"""Section 1.1: CUDA + Triton parity tests (max abs & rel error, FP32 and FP16, tuned & untuned)."""

import pytest
import torch
import torch.nn as nn

from nn_6g.kernels.triton_ln import FusedAddTritonLNReLU, TRITON_AVAILABLE, TritonLNReLU
from nn_6g.models.frozen_triton import NeuralReceiver, NeuralReceiverFused

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and TRITON_AVAILABLE),
    reason="Requires CUDA GPU and Triton",
)


def _abs_and_rel_err(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    diff = (out.float() - ref.float()).abs()
    max_abs = diff.max().item()
    scale = ref.float().abs().max().item()
    max_rel = max_abs / max(scale, 1e-8)
    return max_abs, max_rel


@pytest.mark.parametrize("dtype,abs_tol,rel_tol", [
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 5e-3, 2e-3),
])
@pytest.mark.parametrize("autotune", [False, True])
def test_triton_ln_relu_parity_fp32_and_fp16(dtype, abs_tol, rel_tol, autotune):
    torch.manual_seed(0)
    x = torch.randn(4, 128, 14, 128, device="cuda", dtype=dtype).to(memory_format=torch.channels_last)
    ln = nn.LayerNorm([128, 14, 128]).cuda().to(dtype).eval()
    op = TritonLNReLU(ln, autotune=autotune).cuda().to(dtype).eval()

    with torch.inference_mode():
        ref = torch.relu(ln(x))
        out = op(x)

    assert torch.isfinite(out).all()
    max_abs, max_rel = _abs_and_rel_err(out, ref)
    assert max_abs < abs_tol, f"dtype={dtype} autotune={autotune} max_abs={max_abs:.6f}"
    assert max_rel < rel_tol, f"dtype={dtype} autotune={autotune} max_rel={max_rel:.6f}"


@pytest.mark.parametrize("dtype,abs_tol,rel_tol", [
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 5e-3, 2e-3),
])
def test_fused_add_triton_ln_relu_parity(dtype, abs_tol, rel_tol):
    torch.manual_seed(1)
    z = torch.randn(4, 128, 14, 128, device="cuda", dtype=dtype).to(memory_format=torch.channels_last)
    res = torch.randn(4, 128, 14, 128, device="cuda", dtype=dtype).to(memory_format=torch.channels_last)
    ln = nn.LayerNorm([128, 14, 128]).cuda().to(dtype).eval()
    op = FusedAddTritonLNReLU(ln).cuda().to(dtype).eval()

    with torch.inference_mode():
        ref_res = z + res
        ref_act = torch.relu(ln(ref_res))
        out_res, out_act = op(z, res)

    for name, o, r in [("res", out_res, ref_res), ("act", out_act, ref_act)]:
        max_abs, max_rel = _abs_and_rel_err(o, r)
        assert max_abs < abs_tol, f"{name} dtype={dtype} max_abs={max_abs:.6f}"
        assert max_rel < rel_tol, f"{name} dtype={dtype} max_rel={max_rel:.6f}"


def test_neural_receiver_fused_end_to_end_parity():
    torch.manual_seed(2)
    rx_fp32 = NeuralReceiver(128, 2, 14, 128).cuda().to(memory_format=torch.channels_last).eval()
    rx_fused = NeuralReceiverFused(rx_fp32).cuda().half().to(memory_format=torch.channels_last).eval()

    y = torch.randn(4, 2, 14, 128, dtype=torch.complex64, device="cuda")
    no = torch.full((4,), 0.1, device="cuda")

    with torch.inference_mode():
        ref = rx_fp32(y, no)
        out = rx_fused(y, no)

    assert torch.isfinite(out).all()
    max_abs, max_rel = _abs_and_rel_err(out, ref)
    assert max_abs < 1e-2, f"End-to-end fused max_abs={max_abs:.6f}"
    assert max_rel < 1e-2, f"End-to-end fused max_rel={max_rel:.6f}"
