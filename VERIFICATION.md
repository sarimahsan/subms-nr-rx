# Verification Checklist & Reproduction Matrix

Every claim in this repository maps directly to an executable test or script that writes raw logs to `results/logs/`. Do not publish a claim until its corresponding run passes on target hardware.

## 1. Correctness (Run via `pytest -v`)
- [x] **Triton fused kernel vs PyTorch ref (max abs/rel, FP32 & FP16, tuned & untuned)** -> [tests/test_triton_ln.py](tests/test_triton_ln.py)
- [x] **BatchNorm-folded vs unfolded in eval mode** -> [tests/test_models.py](tests/test_models.py)
- [x] **FP16 vs FP32 LLR/BMD/BLER gap + no NaN/Inf at `-5 dB` and `+12 dB`** -> [tests/test_extreme_snr_and_graphs.py](tests/test_extreme_snr_and_graphs.py) & [results/logs/eval_bler_ber_ood.json](results/logs/eval_bler_ber_ood.json)
- [x] **CUDA Graph replay matches eager after mutating static input buffers** -> [tests/test_extreme_snr_and_graphs.py](tests/test_extreme_snr_and_graphs.py)
- [x] **Compiled LDPC5GDecoder matches eager bit-for-bit (`boxplus-phi`, `minsum`, `iter=8, 20`)** -> [tests/test_ldpc_parity.py](tests/test_ldpc_parity.py)
- [x] **Static `DEMAP_IDX` matches Sionna `ResourceGridDemapper` bit-for-bit** -> [tests/test_demapper_parity.py](tests/test_demapper_parity.py)

## 2. Speed Claims (Verified on Tesla T4 in [results/logs/latency_tesla_t4.json](results/logs/latency_tesla_t4.json))
- [x] CUDA-event timing with warmup, `150` iterations, `p50` and `p95` reported consistently as 3-repeat `mean ± std`
- [x] One-change-at-a-time RX speedup breakdown (`01_stock_fp32_nchw_eager` -> `06_postact_bn_c64`: **`23.7×` at `B=1`**, **`13.9×` at `B=8`**)
- [x] Apples-to-apples LDPC5GDecoder comparison (`29.6×` matched `20it -> 20it` at `B=1`, `14.0×` at `B=8`)
- [x] True end-to-end `UnifiedChain` (`RX + DEMAP_IDX + LDPC5GDecoder`) benchmark with repeat-to-repeat spread (`0.82 ± 0.02 ms` `8it` / `1.20 ± 0.01 ms` `20it` at `B=1` — scoped honestly: RX alone is `< 0.50 ms`, LDPC is next bottleneck)
- [x] Throughput across `B = 1, 8, 32, 64`
- [x] Separate reporting of first-call compile/capture + warmup time vs steady-state latency

## 3. Communication Performance (Verified in [results/logs/eval_bler_ber_ood.json](results/logs/eval_bler_ber_ood.json) & [results/logs/eval_30k_fair_and_multiseed.json](results/logs/eval_30k_fair_and_multiseed.json))
- [x] BLER and BER curves vs SNR for `perfect-CSI`, `LS/LMMSE`, pretrained stock `neural-receiver`, fair 30k `stock_persample_snr`, `PostAct C=64` (FP32 & FP16), and `PostAct C=128` (FP16)
- [x] Multiple LDPC iteration counts (`8, 10, 20, 50`)
- [x] Exact Monte Carlo counts (`100+` target block errors, up to `128,000` blocks) with 95% Wilson confidence intervals plotted in [results/bler_comparison_ci.png](results/bler_comparison_ci.png) & [results/ber_comparison.png](results/ber_comparison.png)

## 4. Robustness Claims (Verified in [results/logs/ablations_multiseed.json](results/logs/ablations_multiseed.json) & [results/logs/eval_30k_fair_and_multiseed.json](results/logs/eval_30k_fair_and_multiseed.json))
- [x] Progressive 3k ablations (`stock_scalar_snr` -> `stock_persample_snr` -> `+ agc` -> `+ pilots` -> `PostAct-BN architecture` C=128 / C=64) across 3 seeds (`mean ± std`)
- [x] Fair 30k `stock_persample_snr` baseline + 3-seed 30k `PostAct C=64` vs `C=128` (`seeds 0, 1, 42`, `std ≤ 0.0002`)
- [x] Identical test seeds and batch counts across all 13 extended OOD scenarios (`100–400 ns`, `3–60 m/s`, CDL-A/B/C/D/E, `-5/+12 dB`)

## 5. Generality Across GPUs (T4-only so far; L4/A100 open)
- [x] Tesla T4 3-repeat telemetry + latency logged ([results/logs/latency_tesla_t4.json](results/logs/latency_tesla_t4.json)), including T4-only Triton untuned vs autotuned check
- [ ] Additional GPU target (L4 / A100) + `python scripts/aggregate_gpu_results.py` *(claims remain Tesla T4-scoped until run)*

## 6. cuDNN 9.29 Report (Partial — healthy 9.24 logged; 9.29 raw log pending)
- [x] Zero-Sionna minimal repro (`scripts/repro_cudnn_cliff.py`) verified on cuDNN `92400` ([results/logs/cudnn_repro_tesla_t4_cudnn92400.json](results/logs/cudnn_repro_tesla_t4_cudnn92400.json)) with `benchmark=False/True`, `cudnn.enabled=False`, and `torch.profiler` trace
- [ ] Commit raw cuDNN `92900` JSON log (both `benchmark=False` and `benchmark=True` + `torch.profiler` kernel trace on same PyTorch wheel)
- [ ] Test a later cuDNN version (`>92900`) and a second GPU before filing upstream

## 7. Reproducibility & Upstream PR
- [x] Single-command rerun: `python scripts/run_all.py --mode full`
- [x] Fixed seeds (`set_seed` + deterministic `pilot_seed=42`), pinned `requirements.txt`, raw JSON logs in `results/logs/`, and standalone plotting script (`scripts/plot_results.py`)
- [x] Upstream Sionna PR opened fixing [NVlabs/sionna#1228](https://github.com/NVlabs/sionna/issues/1228) (tracked in [UPSTREAM_PRS.md](UPSTREAM_PRS.md))
