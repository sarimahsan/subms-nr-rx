#!/usr/bin/env python3
"""Train PostActBNReceiver (Track B) with AMP, CosineAnnealingLR, and per-sample Eb/N0."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque

import torch

from nn_6g.config import SimConfig, build_e2e_system, build_sionna_components
from nn_6g.models.postact_bn import (
    PostActBNReceiver,
    extract_pilot_feats,
    fold_postact_bn,
)
from nn_6g.utils import set_seed


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h {m:02d}m {s:02d}s" if h > 0 else f"{m:02d}m {s:02d}s"


def train_postact(
    channels: int,
    steps: int = 30000,
    batch_size: int = 128,
    lr: float = 1e-3,
    eta_min: float = 1e-5,
    use_amp: bool = True,
    log_every: int = 500,
    ckpt_every: int = 5000,
    out_dir: str = "checkpoints",
    compile_model: bool = True,
    seed: int = 42,
):
    assert torch.cuda.is_available(), "CUDA GPU required for training."
    device = torch.device("cuda")
    os.makedirs(out_dir, exist_ok=True)

    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.reset()

    cfg = SimConfig()
    comps = build_sionna_components(cfg)
    pilot_feats = extract_pilot_feats(comps["resource_grid"], device=device)

    rx = PostActBNReceiver(
        channels=channels,
        num_bits_per_symbol=cfg.num_bits_per_symbol,
        pilot_feats=pilot_feats,
        use_amp=use_amp,
    ).to(device)
    rx = rx.to(memory_format=torch.channels_last)
    rx.channels_last = True

    e2e = build_e2e_system("neural-receiver", cfg=cfg, training=True, rx_module=rx, device=device, comps=comps)
    train_fn = torch.compile(e2e, mode="default") if compile_model else e2e

    opt = torch.optim.Adam(rx.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rx.train()
    print(f"[C={channels:3d}] Starting {steps} steps (bs={batch_size}, amp={use_amp})...", flush=True)

    t_all_start = time.perf_counter()
    t_steady_start = None
    recent_ts: deque[float] = deque(maxlen=51)
    running_rate = None
    amp_skips = 0

    for step in range(1, steps + 1):
        # Fix: sample an independent Eb/N0 per example in the batch
        ebno = torch.empty(batch_size, device=device).uniform_(cfg.ebno_db_min, cfg.ebno_db_max)
        rate = train_fn(batch_size, ebno)
        loss = -rate

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()

        if scaler.get_scale() >= scale_before:
            sched.step()
        else:
            amp_skips += 1

        r_det = rate.detach()
        running_rate = r_det if running_rate is None else (0.98 * running_rate + 0.02 * r_det)

        if step == 1:
            torch.cuda.synchronize()
            now = time.perf_counter()
            t_steady_start = now
            recent_ts.append(now)
            print(
                f"[C={channels:3d}] Step 1 ready in {now - t_all_start:.1f}s | init_rate={r_det.item():.4f} bit",
                flush=True,
            )
            continue

        now = time.perf_counter()
        recent_ts.append(now)

        if step % log_every == 0 or step == steps:
            elapsed_steady = max(now - t_steady_start, 1e-6)
            avg_sps = (step - 1) / elapsed_steady
            win_sps = (
                (len(recent_ts) - 1) / max(recent_ts[-1] - recent_ts[0], 1e-6)
                if len(recent_ts) >= 2
                else avg_sps
            )
            eta_s = (steps - step) / max(avg_sps, 1e-6)
            ms_per_step = 1000.0 / max(win_sps, 1e-6)
            print(
                f"[C={channels:3d}] {step:5d}/{steps} ({100.0 * step / steps:5.1f}%) | "
                f"rate={r_det.item():.4f} (ema={running_rate.item():.4f}) | "
                f"lr={sched.get_last_lr()[0]:.2e} | {ms_per_step:5.1f} ms/st | "
                f"elap {_fmt_time(now - t_all_start)} | ETA {_fmt_time(eta_s)}"
                + (f" | skips={amp_skips}" if amp_skips else ""),
                flush=True,
            )

        if ckpt_every > 0 and step % ckpt_every == 0:
            ckpt_path = os.path.join(out_dir, f"postact_c{channels}_step{step}_fp32.pt")
            torch.save(rx.state_dict(), ckpt_path)
            print(f"[C={channels:3d}] Saved checkpoint -> {ckpt_path}", flush=True)

    torch.cuda.synchronize()
    rx.eval()
    fp32_path = os.path.join(out_dir, f"postact_c{channels}_{steps}_fp32.pt")
    torch.save(rx.state_dict(), fp32_path)

    folded_fp16 = fold_postact_bn(rx, to_fp16=True)
    fp16_path = os.path.join(out_dir, f"postact_c{channels}_{steps}_folded_fp16.pt")
    torch.save(folded_fp16.state_dict(), fp16_path)
    print(
        f"[C={channels:3d}] Finished in {_fmt_time(time.perf_counter() - t_all_start)} | "
        f"Saved {fp32_path} and {fp16_path}",
        flush=True,
    )
    return rx, folded_fp16


def main():
    parser = argparse.ArgumentParser(description="Train PostActBNReceiver (Track B).")
    parser.add_argument("--channels", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for c in args.channels:
        train_postact(
            channels=c,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            use_amp=not args.no_amp,
            out_dir=args.out_dir,
            compile_model=not args.no_compile,
            seed=args.seed,
        )


if __name__ == "__main__":
    sys.exit(main())
