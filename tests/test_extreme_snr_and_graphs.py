"""Section 1.3 & 1.4: Extreme-SNR FP16 stability and CUDA Graph dynamic-input replay parity."""

import math
import pytest
import torch

from nn_6g.models.postact_bn import PostActBNReceiver, fold_postact_bn


def _ebno_db_to_no(ebno_db: float, num_bits_per_symbol: int = 2, coderate: float = 0.5) -> float:
    ebno_lin = 10.0 ** (ebno_db / 10.0)
    return 1.0 / (ebno_lin * num_bits_per_symbol * coderate)


@pytest.mark.parametrize("ebno_db", [-5.0, 2.0, 12.0])
@pytest.mark.parametrize("channels", [64, 128])
def test_extreme_snr_no_nan_inf_fp32_and_fp16(ebno_db, channels):
    """Verify no NaN/Inf and bounded FP16-vs-FP32 LLR gap at -5 dB and +12 dB."""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pilot_feats = torch.randn(1, 3, 14, 128, device=device)
    rx_fp32 = PostActBNReceiver(channels, 2, pilot_feats=pilot_feats, use_amp=False).to(device).eval()

    no_val = _ebno_db_to_no(ebno_db)
    y = torch.randn(8, 2, 14, 128, dtype=torch.complex64, device=device) * math.sqrt(1.0 + no_val)
    no = torch.full((8,), no_val, dtype=torch.float32, device=device)

    with torch.inference_mode():
        ref = rx_fp32(y, no)
    assert torch.isfinite(ref).all(), f"Non-finite FP32 LLRs at Eb/N0={ebno_db} dB"

    if device.type == "cuda":
        rx_fp16 = fold_postact_bn(rx_fp32, to_fp16=True, channels_last=True)
        with torch.inference_mode():
            out = rx_fp16(y, no)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all(), f"Non-finite FP16 LLRs at Eb/N0={ebno_db} dB"
        scale = max(ref.abs().max().item(), 1e-6)
        rel_diff = (out - ref).abs().max().item() / scale
        assert rel_diff < 5e-2, f"FP16 vs FP32 relative LLR gap too large at {ebno_db} dB: {rel_diff:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for CUDAGraph replay test")
@pytest.mark.parametrize("channels", [64, 128])
def test_cudagraph_replay_matches_eager_on_mutated_inputs(channels):
    """Capture CUDAGraph, mutate static input buffers across 3 distinct batches, and verify exact match vs eager."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    pilot_feats = torch.randn(1, 3, 14, 128, device=device)
    rx = PostActBNReceiver(channels, 2, pilot_feats=pilot_feats, use_amp=False).to(device).eval()
    rx_fp16 = fold_postact_bn(rx, to_fp16=True, channels_last=True)

    B = 4
    y_static = torch.randn(B, 2, 14, 128, dtype=torch.complex64, device=device)
    no_static = torch.full((B,), 0.2, dtype=torch.float32, device=device)

    with torch.inference_mode():
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                _ = rx_fp16(y_static, no_static)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_static = rx_fp16(y_static, no_static)
        torch.cuda.synchronize()

        prev_out = None
        for ebno_db in [-5.0, 2.0, 12.0]:
            no_val = _ebno_db_to_no(ebno_db)
            y_new = torch.randn(B, 2, 14, 128, dtype=torch.complex64, device=device) * math.sqrt(1.0 + no_val)
            no_new = torch.full((B,), no_val, dtype=torch.float32, device=device)

            # Mutate static buffers in-place and replay graph
            y_static.copy_(y_new)
            no_static.copy_(no_new)
            g.replay()
            torch.cuda.synchronize()
            graph_out = out_static.clone()

            # Compare against fresh eager forward on the exact same inputs
            eager_out = rx_fp16(y_new, no_new)
            max_diff = (graph_out - eager_out).abs().max().item()
            assert max_diff < 1e-4, f"CUDAGraph replay diverged from eager at {ebno_db} dB: {max_diff}"

            # Ensure output actually changed from previous replay (no stale output buffer)
            if prev_out is not None:
                assert not torch.allclose(graph_out, prev_out), "CUDAGraph output appears stale across mutated inputs!"
            prev_out = graph_out
