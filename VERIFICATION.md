# Verification Checklist & Reproduction Matrix

Every claim in this repository maps directly to an executable test or script that writes raw logs to `results/logs/`. Do not publish a claim until its corresponding run passes on target hardware.

## 1. Correctness (Run via `pytest -v`)
- [ ] **Triton fused kernel vs PyTorch ref (max abs/rel, FP32 & FP16, tuned & untuned)** -> [tests/test_triton_ln.py](tests/test_triton_ln.py)
- [ ] **BatchNorm-folded vs unfolded in eval mode** -> [tests/test_models.py](tests/test_models.py)
- [ ] **FP16 vs FP32 LLR/BMD/BLER gap + no NaN/Inf at `-5 dB` and `+12 dB`** -> [tests/test_extreme_snr_and_graphs.py](tests/test_extreme_snr_and_graphs.py) & [scripts/eval_bler_ood.py](scripts/eval_bler_ood.py)
- [ ] **CUDA Graph replay matches eager after mutating static input buffers** -> [tests/test_extreme_snr_and_graphs.py](tests/test_extreme_snr_and_graphs.py)
- [ ] **Compiled LDPC5GDecoder matches eager bit-for-bit (`boxplus-phi`, `minsum`, `iter=8, 20`)** -> [tests/test_ldpc_parity.py](tests/test_ldpc_parity.py)
- [ ] **Static `DEMAP_IDX` matches Sionna `ResourceGridDemapper` bit-for-bit** -> [tests/test_demapper_parity.py](tests/test_demapper_parity.py)

## 2. Speed Claims (Run via `python scripts/bench_latency.py --burn-in --batches 1 8 32 64 --runs 150`)
- [ ] CUDA-event timing with warmup, `150` iterations, `p50`, `p95`, `p99`, `mean`
- [ ] One-change-at-a-time RX speedup breakdown (`01_stock_fp32_nchw_eager` -> `02_stock_fp16_nhwc_eager` -> `03_triton_fused_fp16_nhwc_eager` -> `04_triton_fused_fp16_nhwc_cudagraph` -> `05_postact_bn_c128` -> `06_postact_bn_c64`)
- [ ] Apples-to-apples LDPC5GDecoder comparison (same iterations, same `cn_update`, same batch)
- [ ] True end-to-end `UnifiedChain` (`RX + DEMAP_IDX + LDPC5GDecoder`) benchmark
- [ ] Throughput across `B = 1, 8, 32, 64`
- [ ] Separate reporting of first-call compile/capture + warmup time vs steady-state latency

## 3. Communication Performance (Run via `python scripts/eval_bler_ood.py --extended-ood --ldpc-iters 8 10 20 50`)
- [ ] BLER and BER curves vs SNR for `perfect-CSI`, `LS/LMMSE`, stock `neural-receiver`, `PostAct C=64` (FP32 & FP16), `PostAct C=128` (FP16)
- [ ] Multiple LDPC iteration counts (`8, 10, 20, 50`)
- [ ] Exact Monte Carlo counts (`100+` target block errors) with 95% Wilson confidence intervals plotted via `python scripts/plot_results.py`

## 4. Robustness Claims (Run via `python scripts/run_ablations.py --seeds 0 1 2 --steps 5000`)
- [ ] Progressive ablations: `stock_scalar_snr` -> `stock_persample_snr` (fair baseline) -> `+ agc` -> `+ pilots` -> `postact_bn_c128` -> `postact_bn_c64`
- [ ] 3 training seeds reported as `mean ± std`
- [ ] Identical test seeds and batch counts across all scenarios
- [ ] Extended OOD suite: delay spreads (`100, 200, 300, 400 ns`), speeds (`3, 10, 30, 60 m/s`), CDL profiles (`A, B, C, D, E`), extreme SNRs (`-5, +12 dB`)

## 5. Generality Across GPUs (T4 / L4 / A100)
- [ ] Run `python scripts/bench_latency.py --burn-in --repeats 3` on each GPU (logs GPU, SM clocks, power, PyTorch/CUDA/cuDNN/Triton versions)
- [ ] Triton tuned (`autotune=True`) vs untuned (`autotune=False`) logged per GPU
- [ ] Aggregate all `results/logs/latency_*.json` via `python scripts/aggregate_gpu_results.py`

## 6. cuDNN 9.29 Reproducer (Run via `python scripts/repro_cudnn_cliff.py`)
- [ ] Zero-Sionna minimal repro across `B = 1, 4, 8, 16, 32`
- [ ] Tests `cudnn.enabled=False`, `cudnn.benchmark=False`, and `cudnn.benchmark=True` on NCHW vs NHWC
- [ ] Captures `torch.profiler` top CUDA kernels at `B=8` into `results/logs/cudnn_repro_*.json`
- [ ] Run across cuDNN `9.29` vs an earlier and later cuDNN version + at least one other GPU

## 7. Reproducibility & Upstream PR
- [ ] Single-command rerun: `python scripts/run_all.py --mode full`
- [ ] Fixed seeds (`set_seed`), pinned `requirements.txt`, raw JSON logs in `results/logs/`, and standalone plotting script (`scripts/plot_results.py`)
- [ ] Upstream Sionna PR includes unit test for per-sample `ebno_db` and before/after numbers
