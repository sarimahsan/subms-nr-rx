#!/usr/bin/env python3
"""Section 4: Controlled robustness ablations & multi-seed mean +/- std evaluation.

Isolates what fixed the 300 ns OOD delay-spread collapse by adding one change at a time:
  1. `stock_scalar_snr`          : Stock NeuralReceiver (Full-LN, C=128) + scalar Eb/N0 per batch
  2. `stock_persample_snr`       : Stock NeuralReceiver (Full-LN, C=128) + per-sample Eb/N0 (fair baseline)
  3. `stock_persample_agc`       : + per-sample AGC (`y * rsqrt(1 + no)`)
  4. `stock_persample_agc_pilots`: + 3 static pilot channels (8-ch input)
  5. `postact_bn_c128`           : + PostAct BatchNorm architecture (C=128, folded)
  6. `postact_bn_c64`            : + PostAct BatchNorm architecture (C=64, folded)

Runs across multiple training seeds (default: `--seeds 0 1 2`), evaluates every variant
with identical test seeds and batch counts across the extended OOD suite (delay spreads
100/200/300/400 ns, Doppler 3/10/30/60 m/s, CDL-A/B/C/D/E, SNR -5/+12 dB), and reports
`mean +/- std`.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch
import torch.nn as nn

from nn_6g.config import SimConfig, build_e2e_system, build_sionna_components
from nn_6g.models.frozen_triton import ResidualBlock
from nn_6g.models.postact_bn import (
    PostActBNReceiver,
    extract_pilot_feats,
    fold_postact_bn,
)
from nn_6g.utils import collect_env_metadata, save_json_log, set_seed


ABLATION_SCENARIOS = [
    ("ID-CDL-C",   "C", 100e-9, 10.0,  2.0),
    ("Speed-3ms",  "C", 100e-9,  3.0,  2.0),
    ("Speed-30ms", "C", 100e-9, 30.0,  2.0),
    ("Speed-60ms", "C", 100e-9, 60.0,  2.0),
    ("DS-200ns",   "C", 200e-9, 10.0,  2.0),
    ("DS-300ns",   "C", 300e-9, 10.0,  2.0),
    ("DS-400ns",   "C", 400e-9, 10.0,  2.0),
    ("CDL-A",      "A", 100e-9, 10.0,  2.0),
    ("CDL-B",      "B", 100e-9, 10.0,  2.0),
    ("CDL-D",      "D", 100e-9, 10.0,  2.0),
    ("CDL-E",      "E", 100e-9, 10.0,  2.0),
    ("SNR-m5dB",   "C", 100e-9, 10.0, -5.0),
    ("SNR-p12dB",  "C", 100e-9, 10.0, 12.0),
]


class AblationFullLNReceiver(nn.Module):
    """Stock Full-LN NeuralReceiver with optional AGC and optional 3 static pilot channels."""

    def __init__(
        self,
        channels: int,
        num_bits_per_symbol: int,
        pilot_feats: torch.Tensor,
        use_agc: bool = False,
        use_pilots: bool = False,
        num_ofdm_symbols: int = 14,
        fft_size: int = 128,
    ):
        super().__init__()
        self.use_agc = use_agc
        self.use_pilots = use_pilots
        self.register_buffer("pilot_feats", pilot_feats.clone())
        in_ch = 8 if use_pilots else 5
        self._input_conv = nn.Conv2d(in_ch, channels, kernel_size=3, padding=1)
        self._blocks = nn.Sequential(*[ResidualBlock(channels, num_ofdm_symbols, fft_size) for _ in range(4)])
        self._output_conv = nn.Conv2d(channels, num_bits_per_symbol, kernel_size=3, padding=1)

    def forward(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        b = y.shape[0]
        no_f32 = no.float().reshape(b, 1, 1, 1)
        if self.use_agc:
            scale = torch.rsqrt(1.0 + no_f32)
            y_r, y_i = y.real * scale, y.imag * scale
        else:
            y_r, y_i = y.real, y.imag
        no_grid = torch.log10(no_f32).expand(b, 1, y.shape[2], y.shape[3])
        feats = [y_r[:, 0:1], y_r[:, 1:2], y_i[:, 0:1], y_i[:, 1:2], no_grid]
        if self.use_pilots:
            feats.append(self.pilot_feats.expand(b, -1, -1, -1))
        z = torch.cat(feats, dim=1)
        return self._output_conv(self._blocks(self._input_conv(z))).permute(0, 2, 3, 1)


def build_variant(name: str, cfg: SimConfig, pilot_feats: torch.Tensor) -> tuple[nn.Module, bool, bool]:
    """Return (model, per_sample_snr, fold_bn)."""
    if name == "stock_scalar_snr":
        return AblationFullLNReceiver(128, cfg.num_bits_per_symbol, pilot_feats, use_agc=False, use_pilots=False), False, False
    if name == "stock_persample_snr":
        return AblationFullLNReceiver(128, cfg.num_bits_per_symbol, pilot_feats, use_agc=False, use_pilots=False), True, False
    if name == "stock_persample_agc":
        return AblationFullLNReceiver(128, cfg.num_bits_per_symbol, pilot_feats, use_agc=True, use_pilots=False), True, False
    if name == "stock_persample_agc_pilots":
        return AblationFullLNReceiver(128, cfg.num_bits_per_symbol, pilot_feats, use_agc=True, use_pilots=True), True, False
    if name == "postact_bn_c128":
        return PostActBNReceiver(128, cfg.num_bits_per_symbol, pilot_feats=pilot_feats, use_amp=False), True, True
    if name == "postact_bn_c64":
        return PostActBNReceiver(64, cfg.num_bits_per_symbol, pilot_feats=pilot_feats, use_amp=False), True, True
    raise ValueError(f"Unknown ablation variant: {name}")


def train_and_eval_variant(
    name: str,
    seed: int,
    steps: int,
    batch_size: int,
    eval_batches: int,
    cfg: SimConfig,
    pilot_feats: torch.Tensor,
    device: torch.device,
    test_seed: int = 2026,
    comps: dict | None = None,
) -> dict[str, float]:
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import CDL

    set_seed(seed)
    rx, per_sample_snr, should_fold = build_variant(name, cfg, pilot_feats)
    rx = rx.to(device)
    e2e = build_e2e_system("neural-receiver", cfg=cfg, training=True, rx_module=rx, device=device, comps=comps)

    opt = torch.optim.Adam(rx.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    rx.train()
    for _ in range(steps):
        if per_sample_snr:
            ebno = torch.empty(batch_size, device=device).uniform_(cfg.ebno_db_min, cfg.ebno_db_max)
        else:
            ebno = torch.empty(1, device=device).uniform_(cfg.ebno_db_min, cfg.ebno_db_max)
        loss = -e2e(batch_size, ebno)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    rx.eval()
    if should_fold:
        e2e._neural_receiver = fold_postact_bn(rx, to_fp16=False, channels_last=False)

    scores: dict[str, float] = {}
    with torch.inference_mode():
        for idx, (sc_name, cdl_m, ds, spd, snr) in enumerate(ABLATION_SCENARIOS):
            set_seed(test_seed + idx * 1000)
            cdl_test = CDL(
                cdl_m, ds, cfg.carrier_frequency, e2e._ut_antenna, e2e._bs_array, "uplink", min_speed=spd
            )
            e2e._channel = OFDMChannel(cdl_test, e2e._resource_grid, normalize_channel=True, return_channel=True)
            vals = [e2e(256, torch.full((256,), snr, device=device)).item() for _ in range(eval_batches)]
            scores[sc_name] = round(float(np.mean(vals)), 5)
    return scores


def main():
    parser = argparse.ArgumentParser(description="Run progressive robustness ablations across multiple seeds.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "stock_scalar_snr",
            "stock_persample_snr",
            "stock_persample_agc",
            "stock_persample_agc_pilots",
            "postact_bn_c128",
            "postact_bn_c64",
        ],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--out-json", type=str, default="results/logs/ablations_multiseed.json")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required."
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    cfg = SimConfig()
    comps = build_sionna_components(cfg)
    pilot_feats = extract_pilot_feats(comps["resource_grid"], device=device)

    per_seed: dict[str, dict[str, dict[str, float]]] = {}
    summary: dict[str, dict[str, dict[str, float]]] = {}

    for name in args.variants:
        per_seed[name] = {}
        for s in args.seeds:
            print(f"[Ablation] {name:28s} | seed={s} | steps={args.steps}...", flush=True)
            per_seed[name][str(s)] = train_and_eval_variant(
                name, s, args.steps, args.batch_size, args.eval_batches, cfg, pilot_feats, device, comps=comps
            )

        summary[name] = {}
        row = []
        for sc_name, *_ in ABLATION_SCENARIOS:
            vals = [per_seed[name][str(s)][sc_name] for s in args.seeds]
            m, sd = float(np.mean(vals)), float(np.std(vals))
            summary[name][sc_name] = {"mean": round(m, 5), "std": round(sd, 5)}
            if sc_name in ("ID-CDL-C", "DS-300ns", "DS-400ns", "Speed-30ms", "CDL-A"):
                row.append(f"{sc_name}:{m:.4f}+/-{sd:.4f}")
        print(f"  => {name:26s} | " + "  ".join(row), flush=True)

    save_json_log(
        {
            "env": collect_env_metadata(),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seeds": args.seeds,
            "per_seed": per_seed,
            "summary_mean_std": summary,
        },
        args.out_json,
    )
    print(f"\nSaved ablation results -> {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
