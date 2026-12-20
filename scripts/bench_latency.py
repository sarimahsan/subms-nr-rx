#!/usr/bin/env python3
"""Sections 2 & 5: Incremental speedup breakdown, B={1,8,32,64} throughput, and UnifiedChain benchmark.

Covers:
- CUDA-event timing with warmup + 100+ iterations, reporting p50, p95, p99, and slots/s.
- Separate reporting of compile/capture + warmup time vs steady-state latency.
- Incremental one-change-at-a-time RX speedup breakdown (stock -> FP16/NHWC -> Triton -> CUDAGraph -> PostAct C=128 -> C=64).
- Triton untuned vs per-GPU autotuned comparison.
- Apples-to-apples LDPC5GDecoder (eager vs compiled, same iter/algo/batch).
- True end-to-end UnifiedChain (RX + static GPU demapper + LDPC5GDecoder) at B={1, 8, 32, 64}.
- Full GPU/clock/power/version metadata saved to JSON for cross-GPU tables (T4 / L4 / A100).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time

import numpy as np
import torch

from nn_6g.config import SimConfig, build_sionna_components
from nn_6g.kernels.triton_ln import TRITON_AVAILABLE
from nn_6g.models.frozen_triton import NeuralReceiver, NeuralReceiverFP16, NeuralReceiverFused
from nn_6g.models.postact_bn import (
    PostActBNReceiver,
    extract_pilot_feats,
    fold_postact_bn,
)
from nn_6g.pipeline import UnifiedChain, extract_demap_indices
from nn_6g.utils import (
    collect_env_metadata,
    query_gpu_telemetry,
    save_json_log,
    set_seed,
    time_cuda_fn,
)


def make_inputs(batch_size: int, cfg: SimConfig, device: torch.device):
    y = torch.randn(batch_size, 2, cfg.num_ofdm_symbols, cfg.fft_size, dtype=torch.complex64, device=device)
    no = torch.full((batch_size,), 0.1, device=device)
    return y, no


def gpu_burn_in(device: torch.device, iters: int = 200):
    a = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    for _ in range(iters):
        a = a @ a
    torch.cuda.synchronize()


def bench_eager_rx(model: torch.nn.Module, batches: list[int], cfg: SimConfig, device: torch.device, runs: int, warmup: int) -> dict:
    out = {}
    for b in batches:
        y, no = make_inputs(b, cfg, device)
        with torch.inference_mode():
            stats = time_cuda_fn(lambda: model(y, no), runs=runs, warmup=warmup)
        stats["slots_per_s"] = round(b * 1000.0 / stats["p50_ms"], 1)
        out[str(b)] = stats
    return out


def bench_cudagraph_rx(model: torch.nn.Module, batches: list[int], cfg: SimConfig, device: torch.device, runs: int, warmup: int) -> dict:
    out = {}
    for b in batches:
        y_s, no_s = make_inputs(b, cfg, device)
        with torch.inference_mode():
            t_cap0 = time.perf_counter()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(warmup):
                    _ = model(y_s, no_s)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _ = model(y_s, no_s)
            torch.cuda.synchronize()
            capture_plus_warmup_ms = (time.perf_counter() - t_cap0) * 1000.0

            stats = time_cuda_fn(g.replay, runs=runs, warmup=10)
            stats["capture_plus_warmup_ms"] = round(capture_plus_warmup_ms, 3)
            stats["slots_per_s"] = round(b * 1000.0 / stats["p50_ms"], 1)
        out[str(b)] = stats
    return out


def bench_ldpc_matched(comps: dict, batches: list[int], device: torch.device, runs: int, warmup: int) -> dict:
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

    enc = LDPC5GEncoder(comps["k"], comps["n"])
    results = {}

    # Eager baseline (boxplus-phi, iter=20)
    dec_eager = LDPC5GDecoder(enc, hard_out=True, cn_update="boxplus-phi", num_iter=20)
    results["eager_boxplus-phi_20it"] = {}
    for b in batches:
        llr = torch.randn(b, 1, 1, comps["n"], device=device)
        with torch.no_grad():
            stats = time_cuda_fn(lambda: dec_eager(llr), runs=min(runs, 50), warmup=5)
        stats["slots_per_s"] = round(b * 1000.0 / stats["p50_ms"], 1)
        results["eager_boxplus-phi_20it"][str(b)] = stats

    # Compiled (reduce-overhead) across matching algorithms and iteration counts
    for cn_update in ["boxplus-phi", "minsum"]:
        for iters in [20, 10, 8]:
            key = f"compiled_{cn_update}_{iters}it"
            results[key] = {}
            torch._dynamo.reset()
            dec = LDPC5GDecoder(enc, hard_out=True, cn_update=cn_update, num_iter=iters)
            dec_c = torch.compile(dec, mode="reduce-overhead")
            for b in batches:
                llr = torch.randn(b, 1, 1, comps["n"], device=device)
                with torch.no_grad():
                    t_comp0 = time.perf_counter()
                    _ = dec_c(llr)
                    torch.cuda.synchronize()
                    compile_ms = (time.perf_counter() - t_comp0) * 1000.0
                    stats = time_cuda_fn(lambda: dec_c(llr), runs=runs, warmup=warmup)
                stats["first_call_compile_ms"] = round(compile_ms, 3)
                stats["slots_per_s"] = round(b * 1000.0 / stats["p50_ms"], 1)
                results[key][str(b)] = stats
    return results


def bench_unified_chain(
    rx_models: list[tuple[str, torch.nn.Module, int]],
    cfg: SimConfig,
    comps: dict,
    batches: list[int],
    device: torch.device,
    runs: int,
    warmup: int,
) -> dict:
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

    enc = LDPC5GEncoder(comps["k"], comps["n"])
    demap_idx = extract_demap_indices(
        comps["resource_grid"], comps["stream_manager"], cfg.num_bits_per_symbol, device=device
    )

    results = {}
    for label, rx_m, iters in rx_models:
        torch._dynamo.reset()
        dec = LDPC5GDecoder(enc, hard_out=True, cn_update="boxplus-phi", num_iter=iters)
        chain = UnifiedChain(rx_m, demap_idx, dec, codeword_len=comps["n"]).to(device).eval()
        chain_c = torch.compile(chain, mode="reduce-overhead")
        results[label] = {}
        row = []
        for b in batches:
            y, no = make_inputs(b, cfg, device)
            with torch.no_grad():
                t_comp0 = time.perf_counter()
                _ = chain_c(y, no)
                torch.cuda.synchronize()
                compile_ms = (time.perf_counter() - t_comp0) * 1000.0
                stats = time_cuda_fn(lambda: chain_c(y, no), runs=runs, warmup=warmup)
            stats["first_call_compile_ms"] = round(compile_ms, 3)
            stats["slots_per_s"] = round(b * 1000.0 / stats["p50_ms"], 1)
            results[label][str(b)] = stats
            row.append(f"B={b}: p50={stats['p50_ms']:.2f}ms p95={stats['p95_ms']:.2f}ms ({stats['slots_per_s']:,.0f}/s)")
        print(f"  {label:24s} | " + " | ".join(row), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Incremental RX, LDPC, and UnifiedChain GPU benchmark.")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--runs", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1, help="Repeat full suite for cloud variance check")
    parser.add_argument("--c64-ckpt", type=str, default=None)
    parser.add_argument("--c128-ckpt", type=str, default=None)
    parser.add_argument("--burn-in", action="store_true")
    parser.add_argument("--skip-stock-cliff", action="store_true", help="Skip stock FP32 B=8/16 if cuDNN 9.29 cliff is too slow")
    parser.add_argument("--out-dir", type=str, default="results/logs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required."
    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.recompile_limit = 64

    env_start = collect_env_metadata()
    gpu_slug = re.sub(r"[^a-zA-Z0-9]+", "_", env_start.get("gpu_name", "gpu")).strip("_").lower()
    print(f"Environment: {env_start['gpu_name']} | PyTorch {env_start['torch']} | cuDNN {env_start['cudnn']} | Triton {env_start['triton']}")

    cfg = SimConfig()
    comps = build_sionna_components(cfg)
    pilot_feats = extract_pilot_feats(comps["resource_grid"], device=device)

    # Build models for incremental breakdown
    rx_stock_fp32 = NeuralReceiver(128, cfg.num_bits_per_symbol, cfg.num_ofdm_symbols, cfg.fft_size).to(device).eval()
    rx_stock_fp16 = NeuralReceiverFP16(128, cfg.num_bits_per_symbol, cfg.num_ofdm_symbols, cfg.fft_size).to(device).eval()
    rx_stock_fp16.load_state_dict(rx_stock_fp32.state_dict())
    rx_stock_fp16 = rx_stock_fp16.half().to(memory_format=torch.channels_last)

    rx64 = PostActBNReceiver(64, cfg.num_bits_per_symbol, pilot_feats=pilot_feats, use_amp=False).to(device).eval()
    rx128 = PostActBNReceiver(128, cfg.num_bits_per_symbol, pilot_feats=pilot_feats, use_amp=False).to(device).eval()
    if args.c64_ckpt:
        rx64.load_state_dict(torch.load(args.c64_ckpt, map_location=device, weights_only=True))
    if args.c128_ckpt:
        rx128.load_state_dict(torch.load(args.c128_ckpt, map_location=device, weights_only=True))
    rx64_fp16 = fold_postact_bn(rx64, to_fp16=True)
    rx128_fp16 = fold_postact_bn(rx128, to_fp16=True)

    all_repeats = []
    for rep in range(args.repeats):
        print(f"\n==================== REPEAT {rep + 1}/{args.repeats} ====================", flush=True)
        if args.burn_in:
            gpu_burn_in(device)
        telemetry_pre = query_gpu_telemetry()

        # 1. Incremental RX breakdown
        rx_breakdown = {}
        stock_batches = [b for b in args.batches if not (args.skip_stock_cliff and b in (8, 16))]
        print("[1/3] Incremental RX breakdown...", flush=True)
        rx_breakdown["01_stock_fp32_nchw_eager"] = bench_eager_rx(
            rx_stock_fp32, stock_batches, cfg, device, runs=min(args.runs, 30), warmup=5
        )
        rx_breakdown["02_stock_fp16_nhwc_eager"] = bench_eager_rx(
            rx_stock_fp16, args.batches, cfg, device, runs=args.runs, warmup=args.warmup
        )
        if TRITON_AVAILABLE:
            rx_fused = NeuralReceiverFused(rx_stock_fp32).to(device).half().to(memory_format=torch.channels_last).eval()
            rx_breakdown["03_triton_fused_fp16_nhwc_eager"] = bench_eager_rx(
                rx_fused, args.batches, cfg, device, runs=args.runs, warmup=args.warmup
            )
            rx_breakdown["04_triton_fused_fp16_nhwc_cudagraph"] = bench_cudagraph_rx(
                rx_fused, args.batches, cfg, device, runs=args.runs, warmup=args.warmup
            )
            # Triton autotune check on single LN+ReLU op at B=8
            from nn_6g.kernels.triton_ln import TritonLNReLU
            ln_ref = torch.nn.LayerNorm([128, cfg.num_ofdm_symbols, cfg.fft_size]).to(device).half().eval()
            x8 = torch.randn(8, 128, cfg.num_ofdm_symbols, cfg.fft_size, device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
            op_untuned = TritonLNReLU(ln_ref, autotune=False).to(device).half().eval()
            op_tuned = TritonLNReLU(ln_ref, autotune=True).to(device).half().eval()
            with torch.inference_mode():
                rx_breakdown["triton_ln_op_b8_untuned"] = time_cuda_fn(lambda: op_untuned(x8), runs=args.runs, warmup=args.warmup)
                rx_breakdown["triton_ln_op_b8_autotuned"] = time_cuda_fn(lambda: op_tuned(x8), runs=args.runs, warmup=args.warmup)

        rx_breakdown["05_postact_bn_c128_folded_fp16_cudagraph"] = bench_cudagraph_rx(
            rx128_fp16, args.batches, cfg, device, runs=args.runs, warmup=args.warmup
        )
        rx_breakdown["06_postact_bn_c64_folded_fp16_cudagraph"] = bench_cudagraph_rx(
            rx64_fp16, args.batches, cfg, device, runs=args.runs, warmup=args.warmup
        )

        # Print concise B=1 and B=8 breakdown summary
        print("\n--- RX Speedup Breakdown (p50 / p95 ms) ---")
        for k_name, v in rx_breakdown.items():
            if not k_name.startswith(("01_", "02_", "03_", "04_", "05_", "06_")):
                continue
            cols = [f"B={b}: {v[str(b)]['p50_ms']:6.2f}/{v[str(b)]['p95_ms']:6.2f}ms" for b in args.batches if str(b) in v]
            print(f"  {k_name:42s} | " + " | ".join(cols))

        # 2. Apples-to-apples LDPC5GDecoder
        print("\n[2/3] Matched LDPC5GDecoder benchmarks...", flush=True)
        ldpc_res = bench_ldpc_matched(comps, args.batches, device, runs=args.runs, warmup=args.warmup)

        # 3. True UnifiedChain (RX + DEMAP_IDX + LDPC5GDecoder)
        print("\n[3/3] UnifiedChain end-to-end GPU benchmarks...", flush=True)
        unified_res = bench_unified_chain(
            [
                ("PostAct C=64  + LDPC(20it)", rx64_fp16, 20),
                ("PostAct C=64  + LDPC(10it)", rx64_fp16, 10),
                ("PostAct C=64  + LDPC(8it)",  rx64_fp16,  8),
                ("PostAct C=128 + LDPC(20it)", rx128_fp16, 20),
                ("PostAct C=128 + LDPC(10it)", rx128_fp16, 10),
            ],
            cfg=cfg,
            comps=comps,
            batches=args.batches,
            device=device,
            runs=args.runs,
            warmup=args.warmup,
        )

        all_repeats.append({
            "repeat": rep + 1,
            "telemetry_pre": telemetry_pre,
            "telemetry_post": query_gpu_telemetry(),
            "rx_breakdown": rx_breakdown,
            "ldpc_matched": ldpc_res,
            "unified_chain": unified_res,
        })

    out_path = os.path.join(args.out_dir, f"latency_{gpu_slug}.json")
    save_json_log({"env": env_start, "batches": args.batches, "repeats": all_repeats}, out_path)
    print(f"\nSaved raw latency log -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
