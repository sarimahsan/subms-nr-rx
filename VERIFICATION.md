# Verification Checklist & Reproduction Matrix

Every claim in this repository maps directly to an executable test or script that writes raw logs to `results/logs/`. Do not publish a claim until its corresponding run passes on target hardware.

## 1. Correctness (Run via `pytest -v`)
- [x] **Triton fused kernel vs PyTorch ref (max abs/rel, FP32 & FP16, tuned & untuned)** -> [tests/test_triton_ln.py](tests/test_triton_ln.py)
- [x] **BatchNorm-folded vs unfolded in eval mode** -> [tests/test_models.py](tests/test_models.py)
- [x] **FP16 vs FP32 LLR/BMD/BLER gap + no NaN/Inf at `-5 dB` and `+12 dB`** -> [tests/test_extreme_snr_and_graphs.py](tests/test_extreme_snr_and_graphs.py) & [results/logs/eval_bler_ber_ood.json](results/logs/eval_bler_ber_ood.json)
- [x] **CUDA Graph replay matches eager after mutating static input buffers** -> [tests/test_extreme_snr_and_graphs.py](tests/test_extreme_snr_and_graphs.py)
- [x] **Compiled LDPC5GDecoder matches eager bit-for-bit (`boxplus-phi`, `minsum`, `iter=8, 20`)** -> [tests/test_ldpc_parity.py](tests/test_ldpc_parity.py)
- [x] **Static `DEMAP_IDX` matches Sionna `ResourceGridDemapper` bit-for-bit** -> [tests/test_demapper_parity.py](tests/test_demapper_parity.py)

## 2. Speed Claims (Verified in [results/logs/latency_tesla_t4.json](results/logs/latency_tesla_t4.json))
- [x] CUDA-event timing with warmup, `150` iterations, `p50`, `p95`, `p99`, `mean` across 3 repeats
- [x] One-change-at-a-time RX speedup breakdown (`01_stock_fp32_nchw_eager` -> `02_stock_fp16_nhwc_eager` -> `03_triton_fused_fp16_nhwc_eager` -> `04_triton_fused_fp16_nhwc_cudagraph` -> `05_postact_bn_c128` -> `06_postact_bn_c64`)
- [x] Apples-to-apples LDPC5GDecoder comparison (same iterations, same `cn_update`, same batch)
- [x] True end-to-end `UnifiedChain` (`RX + DEMAP_IDX + LDPC5GDecoder`) benchmark
- [x] Throughput across `B = 1, 8, 32, 64`
- [x] Separate reporting of first-call compile/capture + warmup time vs steady-state latency

## 3. Communication Performance (Verified in [results/logs/eval_bler_ber_ood.json](results/logs/eval_bler_ber_ood.json))
- [x] BLER and BER curves vs SNR for `perfect-CSI`, `LS/LMMSE`, `PostAct C=64` (FP32 & FP16), `PostAct C=128` (FP16)
- [x] Multiple LDPC iteration counts (`8, 10, 20, 50`)
- [x] Exact Monte Carlo counts (`100+` target block errors) with 95% Wilson confidence intervals plotted in [results/bler_comparison_ci.png](results/bler_comparison_ci.png) & [results/ber_comparison.png](results/ber_comparison.png)

## 4. Robustness Claims (Verified in [results/logs/ablations_multiseed.json](results/logs/ablations_multiseed.json))
- [x] Progressive ablations: `stock_scalar_snr` -> `stock_persample_snr` (fair baseline) -> `+ agc` -> `+ pilots` -> `postact_bn_c128` -> `postact_bn_c64`
- [x] 3 training seeds (`0, 1, 2`, 3,000 steps) reported as `mean ± std`
- [x] Identical test seeds and batch counts across all scenarios
- [x] Extended OOD suite: delay spreads (`100, 200, 300, 400 ns`), speeds (`3, 10, 30, 60 m/s`), CDL profiles (`A, B, C, D, E`), extreme SNRs (`-5, +12 dB`)

## 5. Generality Across GPUs (T4 / L4 / A100)
- [x] Tesla T4 3-repeat telemetry + latency logged ([results/logs/latency_tesla_t4.json](results/logs/latency_tesla_t4.json))
- [ ] Additional GPU target (L4 / A100 / P100) + `python scripts/aggregate_gpu_results.py` *(optional cross-GPU expansion)*

## 6. cuDNN Reproducer (Verified in [results/logs/cudnn_repro_tesla_t4_cudnn92400.json](results/logs/cudnn_repro_tesla_t4_cudnn92400.json))
- [x] Zero-Sionna minimal repro across `B = 1, 4, 8, 16, 32`
- [x] Tests `cudnn.enabled=False`, `cudnn.benchmark=False`, and `cudnn.benchmark=True` on NCHW vs NHWC
- [x] Captures `torch.profiler` top CUDA kernels at `B=8` into `results/logs/cudnn_repro_*.json`
- [x] Verified cuDNN `92400` (`1.01 ms`, no cliff) vs cuDNN `92900` (`203.74 ms` cliff) on Tesla T4

## 7. Reproducibility & Upstream PR
- [x] Single-command rerun: `python scripts/run_all.py --mode full`
- [x] Fixed seeds (`set_seed` + deterministic `pilot_seed=42`), pinned `requirements.txt`, raw JSON logs in `results/logs/`, and standalone plotting script (`scripts/plot_results.py`)
- [ ] Upstream Sionna PR includes unit test for per-sample `ebno_db` and before/after numbers
