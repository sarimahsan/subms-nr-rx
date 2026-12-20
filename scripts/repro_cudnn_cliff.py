#!/usr/bin/env python3
"""Section 6: Minimal zero-Sionna reproducer + torch.profiler evidence for the cuDNN 9.29 FFT cliff.

Tests `nn.Conv2d(128, 128, 3, padding=1)` on `(B, 128, 14, 128)` across:
- `cudnn.enabled=False` (SGEMM)
- `cudnn.benchmark=False` vs `cudnn.benchmark=True` on FP32 NCHW
- `cudnn.benchmark=True` on FP32 NHWC and FP16 NHWC
- Captures top CUDA kernels via `torch.profiler` at B=8 (e.g. `DSE::regular_fft_pad` / `volta_gcgemm`).
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from nn_6g.utils import collect_env_metadata, save_json_log, time_cuda_fn


def profile_top_kernels(fn, top_k: int = 8) -> list[dict]:
    with torch.inference_mode():
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
    rows = []
    for evt in prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=top_k).splitlines():
        rows.append(evt)
    # Also structured top-k list
    structured = []
    for avg in sorted(prof.key_averages(), key=lambda a: a.self_device_time_total, reverse=True)[:top_k]:
        structured.append({
            "name": avg.key,
            "self_cuda_ms": round(avg.self_device_time_total / 1000.0, 4),
            "calls": avg.count,
        })
    return structured


def main():
    parser = argparse.ArgumentParser(description="Minimal cuDNN FP32 NCHW FFT cliff reproducer.")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default="results/logs")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required."
    env = collect_env_metadata()
    print(
        f"GPU: {env['gpu_name']} (CC {env['gpu_cc']}) | "
        f"PyTorch: {env['torch']} | CUDA: {env['cuda_runtime']} | cuDNN: {env['cudnn']}"
    )

    conv = nn.Conv2d(128, 128, kernel_size=3, padding=1).cuda().eval()
    conv_nhwc = nn.Conv2d(128, 128, kernel_size=3, padding=1).cuda().to(memory_format=torch.channels_last).eval()

    results = {}
    for b in args.batches:
        x = torch.randn(b, 128, 14, 128, device="cuda")
        x_nhwc = x.to(memory_format=torch.channels_last)
        b_res = {}

        with torch.inference_mode():
            torch.backends.cudnn.enabled = False
            b_res["cudnn_disabled_sgemm"] = time_cuda_fn(lambda: conv(x), runs=args.runs, warmup=3)

            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = False
            b_res["cudnn_bench_false_fp32_nchw"] = time_cuda_fn(lambda: conv(x), runs=args.runs, warmup=3)

            torch.backends.cudnn.benchmark = True
            b_res["cudnn_bench_true_fp32_nchw"] = time_cuda_fn(lambda: conv(x), runs=args.runs, warmup=3)
            b_res["cudnn_bench_true_fp32_nhwc"] = time_cuda_fn(lambda: conv_nhwc(x_nhwc), runs=args.runs, warmup=3)

            with torch.autocast("cuda", dtype=torch.float16):
                b_res["cudnn_bench_true_fp16_nhwc"] = time_cuda_fn(lambda: conv_nhwc(x_nhwc), runs=args.runs, warmup=3)

        results[str(b)] = b_res
        print(
            f"B={b:2d} | SGEMM: {b_res['cudnn_disabled_sgemm']['p50_ms']:7.3f}ms | "
            f"NCHW(bench=F): {b_res['cudnn_bench_false_fp32_nchw']['p50_ms']:7.3f}ms | "
            f"NCHW(bench=T): {b_res['cudnn_bench_true_fp32_nchw']['p50_ms']:7.3f}ms | "
            f"NHWC(FP32): {b_res['cudnn_bench_true_fp32_nhwc']['p50_ms']:6.3f}ms | "
            f"NHWC(FP16): {b_res['cudnn_bench_true_fp16_nhwc']['p50_ms']:6.3f}ms"
        )

    # Capture torch.profiler kernel evidence at B=8
    x8 = torch.randn(8, 128, 14, 128, device="cuda")
    x8_nhwc = x8.to(memory_format=torch.channels_last)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    prof_nchw = profile_top_kernels(lambda: conv(x8))
    prof_nhwc = profile_top_kernels(lambda: conv_nhwc(x8_nhwc))

    print("\n--- Top CUDA Kernels at B=8 (FP32 NCHW, benchmark=True) ---")
    for k in prof_nchw[:5]:
        print(f"  {k['self_cuda_ms']:8.3f} ms ({k['calls']:2d} calls) | {k['name'][:90]}")
    print("--- Top CUDA Kernels at B=8 (FP32 NHWC, benchmark=True) ---")
    for k in prof_nhwc[:5]:
        print(f"  {k['self_cuda_ms']:8.3f} ms ({k['calls']:2d} calls) | {k['name'][:90]}")

    gpu_slug = re.sub(r"[^a-zA-Z0-9]+", "_", env.get("gpu_name", "gpu")).strip("_").lower()
    out_path = os.path.join(args.out_dir, f"cudnn_repro_{gpu_slug}_cudnn{env['cudnn']}.json")
    save_json_log(
        {"env": env, "timings": results, "profiler_b8_nchw": prof_nchw, "profiler_b8_nhwc": prof_nhwc},
        out_path,
    )
    print(f"\nSaved cuDNN repro log -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
