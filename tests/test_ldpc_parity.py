"""Section 1.5: Compiled LDPC5GDecoder vs Eager LDPC5GDecoder bit-exact parity."""

import pytest
import torch

sionna = pytest.importorskip("sionna")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for compiled LDPC5GDecoder parity")
@pytest.mark.parametrize("cn_update", ["boxplus-phi", "minsum"])
@pytest.mark.parametrize("num_iter", [8, 20])
def test_compiled_ldpc_matches_eager_bit_exact(cn_update, num_iter):
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

    from nn_6g.config import SimConfig, build_sionna_components

    torch.manual_seed(7)
    device = torch.device("cuda")
    cfg = SimConfig()
    comps = build_sionna_components(cfg)
    enc = LDPC5GEncoder(comps["k"], comps["n"])

    dec_eager = LDPC5GDecoder(enc, hard_out=True, cn_update=cn_update, num_iter=num_iter)
    torch._dynamo.reset()
    dec_compiled = torch.compile(dec_eager, mode="reduce-overhead")

    # Generate realistic noisy LLRs from a valid encoded codeword
    with torch.no_grad():
        bits = torch.randint(0, 2, (8, 1, 1, comps["k"]), device=device, dtype=torch.float32)
        cw = enc(bits)
        # BPSK-like LLR at moderate SNR so decoder actively iterates
        llr = (2.0 * cw - 1.0) * 3.0 + torch.randn_like(cw) * 1.5

        out_eager = dec_eager(llr)
        # Warmup + run compiled decoder
        _ = dec_compiled(llr)
        out_compiled = dec_compiled(llr)

    mismatches = (out_eager != out_compiled).sum().item()
    assert mismatches == 0, (
        f"Compiled LDPC ({cn_update}, iter={num_iter}) differed from eager on {mismatches}/{out_eager.numel()} bits"
    )
