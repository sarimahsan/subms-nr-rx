#!/usr/bin/env python3
"""Section 5: Aggregate latency_*.json logs across GPUs (T4, L4, A100, etc.) into a Markdown table."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="Aggregate cross-GPU latency logs into Markdown.")
    parser.add_argument("--log-glob", type=str, default="results/logs/latency_*.json")
    parser.add_argument("--out-md", type=str, default="results/cross_gpu_summary.md")
    args = parser.parse_args()

    paths = sorted(glob.glob(args.log_glob))
    if not paths:
        print(f"No logs matched {args.log_glob}")
        return 1

    lines = [
        "# Cross-GPU Benchmark Summary",
        "",
        "| GPU | PyTorch / cuDNN / Triton | SM Clock / Power | `PostAct C=64` RX `B=1` (p50/p95) | `PostAct C=64` RX `B=8` (p50/p95) | Triton LN `B=8` (Untuned vs Tuned) | Unified `C=64 + LDPC 20it` `B=1 / B=8` |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]

    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        env = data["env"]
        rep = data["repeats"][-1]
        rx = rep["rx_breakdown"]
        uni = rep["unified_chain"]
        tel = rep.get("telemetry_post", {})

        gpu = env.get("gpu_name", os.path.basename(p))
        vers = f"{env.get('torch')} / {env.get('cudnn')} / {env.get('triton')}"
        clk = f"{tel.get('sm_clock', '?')} / {tel.get('power_draw', '?')}"

        c64 = rx.get("06_postact_bn_c64_folded_fp16_cudagraph", {})
        b1 = f"{c64['1']['p50_ms']:.2f} / {c64['1']['p95_ms']:.2f} ms" if "1" in c64 else "—"
        b8 = f"{c64['8']['p50_ms']:.2f} / {c64['8']['p95_ms']:.2f} ms" if "8" in c64 else "—"

        ut = rx.get("triton_ln_op_b8_untuned", {}).get("p50_ms")
        tn = rx.get("triton_ln_op_b8_autotuned", {}).get("p50_ms")
        triton_col = f"{ut:.3f} vs {tn:.3f} ms" if (ut is not None and tn is not None) else "—"

        u20 = uni.get("PostAct C=64  + LDPC(20it)", {})
        u_col = (
            f"{u20['1']['p50_ms']:.2f} / {u20['8']['p50_ms']:.2f} ms"
            if ("1" in u20 and "8" in u20)
            else "—"
        )
        lines.append(f"| {gpu} | `{vers}` | {clk} | {b1} | {b8} | {triton_col} | {u_col} |")

    os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
