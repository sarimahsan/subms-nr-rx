#!/usr/bin/env python3
"""Section 7: Single-command runner to reproduce every verification check and benchmark table."""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_step(title: str, cmd: list[str]) -> None:
    print(f"\n==================== {title} ====================", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run the full nn-6g verification pipeline.")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--c64-ckpt", type=str, default="checkpoints/postact_c64_30000_fp32.pt")
    parser.add_argument("--c128-ckpt", type=str, default="checkpoints/postact_c128_30000_fp32.pt")
    args = parser.parse_args()

    py = sys.executable

    # Section 1: Correctness tests
    run_step("Section 1: Correctness & Parity Tests", [py, "-m", "pytest", "-v"])

    # Section 2 & 5: Incremental RX, matched LDPC, and UnifiedChain latency
    bench_cmd = [
        py, "scripts/bench_latency.py", "--burn-in",
        "--batches", "1", "8", "32", "64",
        "--runs", "100" if args.mode == "quick" else "200",
        "--repeats", "1" if args.mode == "quick" else "3",
    ]
    run_step("Section 2 & 5: Latency & UnifiedChain Benchmarks", bench_cmd)

    # Section 6: cuDNN 9.29 minimal repro + profiler evidence
    run_step("Section 6: cuDNN Minimal Repro & Profiler", [py, "scripts/repro_cudnn_cliff.py"])

    # Section 3: BLER, BER (with 95% CIs) & OOD BMD
    eval_cmd = [
        py, "scripts/eval_bler_ood.py",
        "--c64-ckpt", args.c64_ckpt,
        "--c128-ckpt", args.c128_ckpt,
        "--extended-ood",
        "--ldpc-iters", *(["8", "20"] if args.mode == "quick" else ["8", "10", "20", "50"]),
        "--max-mc-iter", "200" if args.mode == "quick" else "1000",
    ]
    run_step("Section 3: BLER/BER & Extended OOD Evaluation", eval_cmd)
    run_step("Section 3 & 7: Regenerate Figures", [py, "scripts/plot_results.py"])

    # Section 4: Controlled robustness ablations (multi-seed)
    abl_cmd = [
        py, "scripts/run_ablations.py",
        "--seeds", *(["0", "1"] if args.mode == "quick" else ["0", "1", "2"]),
        "--steps", "1500" if args.mode == "quick" else "5000",
    ]
    run_step("Section 4: Multi-Seed Robustness Ablations", abl_cmd)

    # Section 5: Cross-GPU Markdown aggregator
    run_step("Section 5: Cross-GPU Summary Table", [py, "scripts/aggregate_gpu_results.py"])
    print("\nAll verification stages completed successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
