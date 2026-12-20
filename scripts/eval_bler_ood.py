#!/usr/bin/env python3
"""Section 3: End-to-end BLER & BER evaluation (with 95% Wilson CIs) + extended OOD BMD stress test.

Covers:
- BLER and BER curves vs SNR for: perfect-CSI, LS/LMMSE baseline, stock neural-receiver,
  PostAct C=64 (FP32 & Folded FP16), PostAct C=128 (FP32 & Folded FP16).
- Multiple LDPC iteration counts (default: 8, 10, 20, 50).
- Exact Monte Carlo counts (block_errors, num_blocks, bit_errors, num_bits) with 100+
  target block errors per point so plotting scripts can draw 95% Wilson error bars.
- Identical test seeds across all systems and OOD scenarios (including extended delay
  spreads 100/200/300/400 ns, speeds 3/10/30/60 m/s, and CDL-A/B/C/D/E).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

from nn_6g.config import SimConfig, build_e2e_system, build_sionna_components
from nn_6g.models.postact_bn import (
    PostActBNReceiver,
    extract_pilot_feats,
    fold_postact_bn,
)
from nn_6g.utils import collect_env_metadata, save_json_log, set_seed, wilson_ci


CORE_OOD_SCENARIOS = [
    ("ID-CDL-C",   "C", 100e-9, 10.0,  2.0),
    ("Speed-30ms", "C", 100e-9, 30.0,  2.0),
    ("DS-300ns",   "C", 300e-9, 10.0,  2.0),
    ("CDL-A",      "A", 100e-9, 10.0,  2.0),
    ("SNR-m5dB",   "C", 100e-9, 10.0, -5.0),
    ("SNR-p12dB",  "C", 100e-9, 10.0, 12.0),
]

EXTENDED_OOD_SCENARIOS = CORE_OOD_SCENARIOS + [
    ("DS-200ns",   "C", 200e-9, 10.0,  2.0),
    ("DS-400ns",   "C", 400e-9, 10.0,  2.0),
    ("Speed-3ms",  "C", 100e-9,  3.0,  2.0),
    ("Speed-60ms", "C", 100e-9, 60.0,  2.0),
    ("CDL-B",      "B", 100e-9, 10.0,  2.0),
    ("CDL-D",      "D", 100e-9, 10.0,  2.0),
    ("CDL-E",      "E", 100e-9, 10.0,  2.0),
]


def load_postact_pair(channels: int, fp32_ckpt: str, cfg: SimConfig, pilot_feats: torch.Tensor, device: torch.device):
    rx_fp32 = PostActBNReceiver(channels, cfg.num_bits_per_symbol, pilot_feats=pilot_feats, use_amp=False).to(device)
    rx_fp32.load_state_dict(torch.load(fp32_ckpt, map_location=device, weights_only=True))
    rx_fp32.eval()
    rx_fp16 = fold_postact_bn(rx_fp32, to_fp16=True)
    return rx_fp32, rx_fp16


def run_ood_bmd(
    models: dict[str, torch.nn.Module],
    cfg: SimConfig,
    device: torch.device,
    scenarios: list[tuple[str, str, float, float, float]],
    batch_size: int = 256,
    num_batches: int = 4,
    test_seed: int = 2026,
    comps: dict | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate BMD rate across all scenarios using identical test seeds and batch counts."""
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import CDL

    print(f"\n--- OOD BMD Stress Test ({len(scenarios)} scenarios, {num_batches}x{batch_size} slots/scenario, seed={test_seed}) ---")
    e2e = build_e2e_system("neural-receiver", cfg=cfg, training=True, device=device, comps=comps)
    out: dict[str, dict[str, float]] = {}

    for label, rx_m in models.items():
        e2e._neural_receiver = rx_m.eval()
        out[label] = {}
        row = []
        with torch.inference_mode():
            for idx, (sc_name, cdl_m, ds, spd, snr) in enumerate(scenarios):
                # Identical RNG state per scenario across every model
                set_seed(test_seed + idx * 1000)
                cdl_test = CDL(
                    cdl_m, ds, cfg.carrier_frequency, e2e._ut_antenna, e2e._bs_array, "uplink", min_speed=spd
                )
                e2e._channel = OFDMChannel(cdl_test, e2e._resource_grid, normalize_channel=True, return_channel=True)
                rates = []
                for _ in range(num_batches):
                    r = e2e(batch_size, torch.full((batch_size,), snr, device=device)).item()
                    assert np.isfinite(r), f"Non-finite BMD rate for {label} on {sc_name}!"
                    rates.append(r)
                mean_r = float(np.mean(rates))
                out[label][sc_name] = round(mean_r, 5)
                row.append(f"{sc_name}:{mean_r:.4f}")
        print(f"  {label:28s} | " + "  ".join(row[:6]), flush=True)
    return out


def eval_ber_bler_with_counts(
    model: torch.nn.Module,
    ebno_dbs: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    num_target_block_errors: int = 100,
    max_mc_iter: int = 1000,
    target_bler: float = 1e-4,
    test_seed: int = 2026,
) -> dict[str, list[float]]:
    """Run Monte Carlo BER/BLER sweep with exact error counts and 95% Wilson CIs."""
    torch._dynamo.reset()
    compiled = torch.compile(model.eval(), mode="default")

    bers, blers = [], []
    bit_errs_list, num_bits_list = [], []
    blk_errs_list, num_blks_list = [], []
    stopped_idx = len(ebno_dbs)

    for idx, snr in enumerate(ebno_dbs):
        set_seed(test_seed + idx)
        bit_errs = 0
        num_bits = 0
        blk_errs = 0
        num_blks = 0
        snr_t = torch.tensor(float(snr), device=device)

        with torch.no_grad():
            for _ in range(max_mc_iter):
                b, b_hat = compiled(batch_size, snr_t)
                diff = (b != b_hat)
                be = int(diff.sum().item())
                bke = int(diff.any(dim=-1).sum().item())
                bit_errs += be
                num_bits += int(b.numel())
                blk_errs += bke
                num_blks += int(b.shape[0])
                if blk_errs >= num_target_block_errors:
                    break

        ber = bit_errs / max(num_bits, 1)
        bler = blk_errs / max(num_blks, 1)
        bers.append(ber)
        blers.append(bler)
        bit_errs_list.append(bit_errs)
        num_bits_list.append(num_bits)
        blk_errs_list.append(blk_errs)
        num_blks_list.append(num_blks)
        print(
            f"  Eb/N0={snr:5.1f} dB | BER={ber:.3e} | BLER={bler:.3e} "
            f"({blk_errs:3d}/{num_blks:6d} blks)",
            flush=True,
        )
        if bler < target_bler or blk_errs == 0:
            stopped_idx = idx + 1
            break

    # Pad remaining SNR points with 0.0 for aligned arrays
    pad = len(ebno_dbs) - stopped_idx
    bers += [0.0] * pad
    blers += [0.0] * pad
    bit_errs_list += [0] * pad
    num_bits_list += [0] * pad
    blk_errs_list += [0] * pad
    num_blks_list += [0] * pad

    ci_lo, ci_hi = wilson_ci(np.array(blk_errs_list), np.maximum(np.array(num_blks_list), 1))
    return {
        "ber": bers,
        "bler": blers,
        "bit_errors": bit_errs_list,
        "num_bits": num_bits_list,
        "block_errors": blk_errs_list,
        "num_blocks": num_blks_list,
        "bler_ci95_low": ci_lo.tolist(),
        "bler_ci95_high": ci_hi.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate BLER, BER (with CIs), and extended OOD BMD.")
    parser.add_argument("--c64-ckpt", type=str, default="checkpoints/postact_c64_30000_fp32.pt")
    parser.add_argument("--c128-ckpt", type=str, default="checkpoints/postact_c128_30000_fp32.pt")
    parser.add_argument("--stock-ckpt", type=str, default="neural_receiver_weights")
    parser.add_argument("--ldpc-iters", type=int, nargs="+", default=[8, 10, 20, 50])
    parser.add_argument("--target-block-errors", type=int, default=100)
    parser.add_argument("--max-mc-iter", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--extended-ood", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-bler", action="store_true")
    parser.add_argument("--out-json", type=str, default="results/logs/eval_bler_ber_ood.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required."
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.recompile_limit = 64

    cfg = SimConfig()
    comps = build_sionna_components(cfg)
    pilot_feats = extract_pilot_feats(comps["resource_grid"], device=device)

    rx64_fp32, rx64_fp16 = load_postact_pair(64, args.c64_ckpt, cfg, pilot_feats, device)
    rx128_fp32, rx128_fp16 = load_postact_pair(128, args.c128_ckpt, cfg, pilot_feats, device)

    for label, rx_m in [("C=64", rx64_fp32), ("C=128", rx128_fp32)]:
        pilot_diff = (rx_m.pilot_feats.float() - pilot_feats.float()).abs().max().item()
        if pilot_diff > 1e-5:
            print(
                f"WARNING: [{label}] checkpoint pilot_feats differ from deterministic ResourceGrid "
                f"(max_diff={pilot_diff:.4f}). Re-train with deterministic pilot_seed={cfg.pilot_seed}!",
                flush=True,
            )

    # 1. FP32 unfolded vs FP16 folded parity
    parity = {}
    with torch.inference_mode():
        y_chk = torch.randn(32, 2, cfg.num_ofdm_symbols, cfg.fft_size, dtype=torch.complex64, device=device)
        no_chk = torch.full((32,), 0.2, device=device)
        for name, m32, m16 in [("C=64", rx64_fp32, rx64_fp16), ("C=128", rx128_fp32, rx128_fp16)]:
            ref = m32(y_chk, no_chk)
            out = m16(y_chk, no_chk)
            diff = (out - ref).abs().max().item()
            scale = ref.abs().max().item()
            parity[name] = {"max_abs_diff": diff, "scale": scale, "rel_diff": diff / max(scale, 1e-8)}
            print(f"[{name}] FP32 vs Folded-FP16 max abs LLR diff: {diff:.6f} (scale={scale:.2f}, rel={diff/scale:.4%})")

    # 2. OOD BMD stress test (includes FP32 vs FP16 BMD gap check!)
    scenarios = EXTENDED_OOD_SCENARIOS if args.extended_ood else CORE_OOD_SCENARIOS
    ood_res = run_ood_bmd(
        {
            "PostAct C=64  FP32": rx64_fp32,
            "PostAct C=64  Folded-FP16": rx64_fp16,
            "PostAct C=128 FP32": rx128_fp32,
            "PostAct C=128 Folded-FP16": rx128_fp16,
        },
        cfg=cfg,
        device=device,
        scenarios=scenarios,
        test_seed=args.seed,
        comps=comps,
    )

    curves = {}
    ebno_dbs = cfg.eval_ebno_dbs
    if not args.skip_bler:
        if not args.skip_baselines:
            for base_name in ["baseline-perfect-csi", "baseline-ls-estimation"]:
                print(f"\nEvaluating {base_name} (LDPC 20it)...", flush=True)
                m = build_e2e_system(base_name, cfg=cfg, training=False, ldpc_num_iter=20, device=device, comps=comps)
                curves[base_name] = eval_ber_bler_with_counts(
                    m, ebno_dbs, device, args.batch_size, args.target_block_errors, args.max_mc_iter, test_seed=args.seed
                )

        if os.path.exists(args.stock_ckpt):
            print("\nEvaluating stock neural-receiver (LDPC 20it)...", flush=True)
            m_stock = build_e2e_system("neural-receiver", cfg=cfg, training=False, ldpc_num_iter=20, device=device, comps=comps)
            m_stock._neural_receiver.load_state_dict(
                torch.load(args.stock_ckpt, map_location=device, weights_only=True)
            )
            curves["stock-neural-receiver (20it)"] = eval_ber_bler_with_counts(
                m_stock, ebno_dbs, device, args.batch_size, args.target_block_errors, args.max_mc_iter, test_seed=args.seed
            )

        # Evaluate PostAct C=64 and C=128 across requested LDPC iterations (e.g. 8, 10, 20, 50)
        for label_prefix, rx_m in [
            ("PostAct C=64  FP16", rx64_fp16),
            ("PostAct C=128 FP16", rx128_fp16),
        ]:
            for iters in args.ldpc_iters:
                label = f"{label_prefix} (LDPC {iters}it)"
                print(f"\nEvaluating {label}...", flush=True)
                m = build_e2e_system(
                    "neural-receiver", cfg=cfg, training=False, rx_module=rx_m, ldpc_num_iter=iters, device=device, comps=comps
                )
                curves[label] = eval_ber_bler_with_counts(
                    m, ebno_dbs, device, args.batch_size, args.target_block_errors, args.max_mc_iter, test_seed=args.seed
                )

        # Also check FP32 vs FP16 BLER gap at LDPC 20it for C=64
        print("\nEvaluating PostAct C=64  FP32 (LDPC 20it) for FP32-vs-FP16 BLER parity...", flush=True)
        m32 = build_e2e_system(
            "neural-receiver", cfg=cfg, training=False, rx_module=rx64_fp32, ldpc_num_iter=20, device=device, comps=comps
        )
        curves["PostAct C=64  FP32 (LDPC 20it)"] = eval_ber_bler_with_counts(
            m32, ebno_dbs, device, args.batch_size, args.target_block_errors, args.max_mc_iter, test_seed=args.seed
        )

    save_json_log(
        {
            "env": collect_env_metadata(),
            "seed": args.seed,
            "ebno_dbs": ebno_dbs.tolist(),
            "fp32_vs_fp16_parity": parity,
            "ood_bmd": ood_res,
            "curves": curves,
        },
        args.out_json,
    )
    print(f"\nSaved full evaluation log -> {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
