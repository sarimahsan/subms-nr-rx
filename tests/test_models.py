"""Unit and numerical parity tests for PostActBNReceiver and stock NeuralReceiver."""

import pytest
import torch
import torch.nn as nn

from nn_6g.models.frozen_triton import NeuralReceiver
from nn_6g.models.postact_bn import PostActBNReceiver, fold_postact_bn


@pytest.mark.parametrize("channels", [64, 128])
def test_postact_forward_shape_and_fp32_output(channels):
    pilot_feats = torch.randn(1, 3, 14, 128)
    rx = PostActBNReceiver(channels=channels, num_bits_per_symbol=2, pilot_feats=pilot_feats, use_amp=False).eval()
    y = torch.randn(4, 2, 14, 128, dtype=torch.complex64)
    no = torch.full((4,), 0.25, dtype=torch.float32)

    with torch.inference_mode():
        llr = rx(y, no)

    assert llr.shape == (4, 14, 128, 2)
    assert llr.dtype == torch.float32
    assert torch.isfinite(llr).all()


@pytest.mark.parametrize("channels", [64, 128])
def test_postact_bn_folding_exact_fp32(channels):
    torch.manual_seed(0)
    pilot_feats = torch.randn(1, 3, 14, 128)
    rx = PostActBNReceiver(channels=channels, num_bits_per_symbol=2, pilot_feats=pilot_feats, use_amp=False)

    # Populate non-trivial running stats via one training forward pass
    rx.train()
    y_tr = torch.randn(8, 2, 14, 128, dtype=torch.complex64)
    no_tr = torch.linspace(0.05, 1.0, 8)
    _ = rx(y_tr, no_tr)
    rx.eval()

    folded_fp32 = fold_postact_bn(rx, to_fp16=False, channels_last=False)

    # Verify 100% of BatchNorm2d layers are folded away
    assert not any(isinstance(m, nn.BatchNorm2d) for m in folded_fp32.modules())

    with torch.inference_mode():
        y = torch.randn(4, 2, 14, 128, dtype=torch.complex64)
        no = torch.full((4,), 0.2)
        ref = rx(y, no)
        out = folded_fp32(y, no)

    max_diff = (out - ref).abs().max().item()
    assert max_diff < 1e-4, f"Folded FP32 diverged from unfolded FP32: {max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for FP16 NHWC parity check")
@pytest.mark.parametrize("channels", [64, 128])
def test_postact_folded_fp16_cuda_parity(channels):
    torch.manual_seed(42)
    device = torch.device("cuda")
    pilot_feats = torch.randn(1, 3, 14, 128, device=device)
    rx = PostActBNReceiver(channels=channels, num_bits_per_symbol=2, pilot_feats=pilot_feats, use_amp=False).to(device)
    rx.eval()
    folded_fp16 = fold_postact_bn(rx, to_fp16=True, channels_last=True)

    with torch.inference_mode():
        y = torch.randn(8, 2, 14, 128, dtype=torch.complex64, device=device)
        no = torch.full((8,), 0.2, device=device)
        ref = rx(y, no)
        out = folded_fp16(y, no)

    assert out.dtype == torch.float32
    max_diff = (out - ref).abs().max().item()
    assert max_diff < 5e-2, f"Folded FP16 max abs diff too large: {max_diff}"


def test_stock_neural_receiver_shape():
    rx = NeuralReceiver(num_conv_channels=32, num_bits_per_symbol=2, num_ofdm_symbols=14, fft_size=128).eval()
    y = torch.randn(2, 2, 14, 128, dtype=torch.complex64)
    no = torch.full((2,), 0.1)
    with torch.inference_mode():
        out = rx(y, no)
    assert out.shape == (2, 14, 128, 2)
