# Sub-0.5 ms 5G NR OFDM Neural Receiver & LDPC5GDecoder (`nn-6g`)

Real-time GPU systems optimization and architectural redesign of NVIDIA Sionna's 5G NR OFDM neural receiver (`tutorials/phy/Neural_Receiver.ipynb`) and `LDPC5GDecoder` pipeline on **NVIDIA Tesla T4 (`SM_75`)**.

- **Waveform:** 5G NR 30 kHz SCS (`0.50 ms` slot budget), 14 OFDM symbols, 128 subcarriers, QPSK, rate-1/2 5G LDPC, 1×2 SIMO uplink over 3GPP CDL-C (`10 m/s`, `100 ns` delay spread, deterministic `pilot_seed=42`).
- **Headline Result:** `PostActBNReceiver (C=64, Folded FP16 NHWC + CUDA Graph)` runs in **`0.21 ms` (`B=1`) / `0.80 ms` (`B=8`, 10,087 slots/s)** — **24× faster** at `B=1` and **14× faster** at `B=8` than stock eager — reaches `BLER ≤ 1e-4` at **`1.0 dB`** (within `0.5 dB` of oracle Perfect-CSI, **`4.5 dB` ahead of LS/LMMSE**, and **0.00 dB FP16 loss** vs FP32), runs the **entire `RX + Demapper + LDPC(8it)` chain in `0.82 ms` (`B=1`)**, and eliminates OOD delay-spread collapse (`+0.143` bit BMD at `400 ns` over Full-LN).

---

## Key Engineering & ML Findings

1. **Hardware–Accuracy Co-Design (`PostActBNReceiver`, `src/nn_6g/models/postact_bn.py`):**
   - **Controlled 3-Seed Ablation Finding (`results/logs/ablations_multiseed.json`):**
     - Fixing the stock Sionna training bug (sampling per-sample `ebno_db` instead of a single scalar per batch) lifts `ID-CDL-C` from `0.732 -> 0.803` and `DS-300ns` from `0.542 -> 0.689`.
     - Adding explicit pilot channels *alone* to spatial Full-LayerNorm does **not** fix OOD delay-spread collapse (`DS-300ns = 0.694`, `DS-400ns = 0.637`).
     - **Replacing spatial Full-LayerNorm with Post-Activation BatchNorm** (`Conv -> BN -> ReLU`, linear skip path, 100% folded into `Conv2d` via `fuse_conv_bn_eval`) is what eliminates the OOD collapse: `DS-300ns` jumps `0.694 -> 0.789` (`+0.094`, std drops `4.7×`), `DS-400ns` jumps `0.637 -> 0.780` (`+0.143`), `CDL-B` `+0.075`, and LOS `CDL-D/E` `+0.054`.
     - **No Pareto tradeoff:** Even `PostAct C=64` (4× fewer conv FLOPs) beats every Full-LN `C=128` variant across every OOD delay-spread and channel-profile test.
   - **Zero FP16 Quantization Degradation:** Folded FP16 matches unfolded FP32 to **5 decimal places** across 13/13 OOD scenarios for `C=128` (`rel_diff = 0.12%`) and 11/13 for `C=64` (`rel_diff = 0.25%`), with identical `BLER = 8.59e-5` at `1.0 dB`.

2. **Track A — Frozen-Weight Drop-In Optimization (`src/nn_6g/kernels/triton_ln.py`, `src/nn_6g/models/frozen_triton.py`):**
   - Stock `nn.LayerNorm([128, 14, 128])` normalizes `229,376` elements per sample with only `B` thread blocks, starving T4's 40 SMs and holding `3.67M` affine params (76% of the model).
   - A **2-pass tiled Triton kernel** (`ResidualAdd + LayerNorm + ReLU`) paired with FP16 `NHWC` and `torch.cuda.CUDAGraph` cuts stock eager latency from `4.93 ms -> 0.49 ms` (`B=1`, **10.1×**) and `11.03 ms -> 2.54 ms` (`B=8`, **4.3×**) with zero retraining.

3. **True End-to-End `UnifiedChain` (`RX + Static GPU Demapper + Compiled LDPC5GDecoder`, `src/nn_6g/pipeline.py`):**
   - Pre-extracting static GPU gather indices (`DEMAP_IDX`) eliminates `ResourceGridDemapper`'s lazy CPU NumPy overhead (verified bit-exact via `torch.equal`), enabling full-graph compilation of `UnifiedChain`.
   - `PostAct C=64 + LDPC(8it)` runs end-to-end in **`0.82 ms` (`B=1`) / `1.50 ms` (`B=8`)**; `PostAct C=64 + LDPC(20it)` runs in **`1.20 ms` (`B=1`) / `1.85 ms` (`B=8`)**.

4. **cuDNN Version-Specific Regression & Deterministic Pilot Seeding:**
   - Isolated a `>200×` `B=8` `NCHW` FP32 conv cliff (`203.74 ms` on cuDNN `92900` vs `1.01 ms` on cuDNN `92400` in [cudnn_repro_tesla_t4_cudnn92400.json](results/logs/cudnn_repro_tesla_t4_cudnn92400.json)); `NHWC + FP16` stays at **`0.30 ms`** regardless of cuDNN version.
   - Fixed a Sionna 2.x cross-process pitfall where `ResourceGrid(pilot_pattern="kronecker")` draws unseeded random QPSK pilots across train/eval calls; `build_sionna_components()` now fixes `pilot_seed=42` without perturbing caller RNG.

---

## Verified Benchmark & Accuracy Results (Tesla T4)

### Incremental RX & End-to-End `UnifiedChain` Latency (3-Repeat Mean `p50`, [latency_tesla_t4.json](results/logs/latency_tesla_t4.json))

| Configuration | `B=1` | `B=8` | `B=32` | `B=64` | `B=8` Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_stock_fp32_nchw_eager` | `4.93 ms` | `11.03 ms` | `30.30 ms` | `61.27 ms` | `726 slots/s` |
| `02_stock_fp16_nhwc_eager` | `3.82 ms` | `7.14 ms` | `20.04 ms` | `37.19 ms` | `1,121 slots/s` |
| `03_triton_fused_fp16_nhwc_eager` | `2.87 ms` | `2.99 ms` | `11.03 ms` | `21.31 ms` | `2,700 slots/s` |
| `04_triton_fused_fp16_nhwc_cudagraph` (Track A) | **`0.49 ms`** | `2.54 ms` | `10.86 ms` | `20.86 ms` | `3,158 slots/s` |
| `05_postact_bn_c128_folded_fp16_cudagraph` (Track B1) | **`0.40 ms`** | `2.30 ms` | `9.47 ms` | `18.26 ms` | `3,486 slots/s` |
| `06_postact_bn_c64_folded_fp16_cudagraph` (Track B2) | **`0.21 ms`** | **`0.80 ms`** | **`3.53 ms`** | **`6.87 ms`** | **`10,087 slots/s`** |
| **`UnifiedChain`: `PostAct C=64 + LDPC(8it)`** | **`0.82 ms`** | **`1.50 ms`** | `3.96 ms` | `7.70 ms` | `5,348 slots/s` |
| **`UnifiedChain`: `PostAct C=64 + LDPC(20it)`** | **`1.20 ms`** | **`1.85 ms`** | `5.51 ms` | `10.96 ms` | `4,334 slots/s` |
| **`UnifiedChain`: `PostAct C=128 + LDPC(10it)`** | `1.36 ms` | `2.50 ms` | `9.70 ms` | `19.15 ms` | `3,205 slots/s` |
| **`UnifiedChain`: `PostAct C=128 + LDPC(20it)`** | `1.63 ms` | `2.85 ms` | `10.62 ms` | `21.40 ms` | `2,810 slots/s` |

### Controlled 3-Seed Robustness Ablations (3,000 steps, `mean ± std`, [ablations_multiseed.json](results/logs/ablations_multiseed.json))

| Variant | `ID-CDL-C` | `Speed-60ms` | `DS-300ns` | `DS-400ns` | `CDL-B` | `CDL-D` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `stock_scalar_snr` | `0.7320 ± 0.0013` | `0.7126 ± 0.0011` | `0.5421 ± 0.0266` | `0.4614 ± 0.0458` | `0.6611 ± 0.0054` | `0.7572 ± 0.0066` |
| 2. `stock_persample_snr` | `0.8030 ± 0.0071` | `0.7853 ± 0.0064` | `0.6894 ± 0.0123` | `0.6282 ± 0.0223` | `0.7305 ± 0.0056` | `0.7748 ± 0.0057` |
| 3. `stock_persample_agc` | `0.8076 ± 0.0008` | `0.7902 ± 0.0004` | `0.6963 ± 0.0223` | `0.6399 ± 0.0367` | `0.7357 ± 0.0034` | `0.7662 ± 0.0023` |
| 4. `stock_persample_agc_pilots` | `0.7769 ± 0.0155` | `0.7599 ± 0.0168` | `0.6942 ± 0.0169` | `0.6372 ± 0.0127` | `0.7157 ± 0.0120` | `0.7738 ± 0.0058` |
| 5. **`postact_bn_c128`** | **`0.8125 ± 0.0032`** | **`0.8080 ± 0.0030`** | **`0.7886 ± 0.0036`** | **`0.7799 ± 0.0036`** | **`0.7907 ± 0.0035`** | **`0.8281 ± 0.0018`** |
| 6. **`postact_bn_c64`** | `0.7927 ± 0.0079` | `0.7889 ± 0.0078` | `0.7708 ± 0.0072` | `0.7625 ± 0.0072` | `0.7737 ± 0.0067` | `0.8176 ± 0.0037` |

### 30k-Step Extended 13-Scenario OOD BMD & End-to-End BLER ([eval_bler_ber_ood.json](results/logs/eval_bler_ber_ood.json))

| Model (30k Folded FP16) | `ID-CDL-C` | `Speed-60ms` | `DS-300ns` | `DS-400ns` | `CDL-A` | `CDL-B` | `CDL-D` | `SNR +12 dB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PostAct C=64` (FP16)** | `0.8435` | `0.8391` | `0.8235` | `0.8129` | `0.8458` | `0.8164` | `0.8396` | `1.0000` |
| **`PostAct C=128` (FP16)** | **`0.8459`** | **`0.8406`** | **`0.8264`** | **`0.8159`** | **`0.8480`** | **`0.8194`** | **`0.8417`** | **`1.0000`** |

| System | `Eb/N0` for `BLER ≤ 1e-4` | BLER @ `0.0 dB` | BLER @ `1.0 dB` |
| :--- | :---: | :---: | :---: |
| `baseline-perfect-csi` (20it, oracle) | `0.5 dB` (`7.81e-5`) | `2.11e-4` | `0` |
| **`PostAct C=128 FP16 (LDPC 50it)`** | **`0.5 dB`** (`9.38e-5`) | **`1.95e-4`** | **`0`** |
| **`PostAct C=128 FP16 (LDPC 20it)`** | **`1.0 dB`** (`6.25e-5`) | `4.69e-4` | `6.25e-5` |
| **`PostAct C=64  FP16 (LDPC 20it)`** | **`1.0 dB`** (`8.59e-5`) | `5.86e-4` | `8.59e-5` |
| **`PostAct C=64  FP32 (LDPC 20it)`** | **`1.0 dB`** (`8.59e-5`) | `5.78e-4` | `8.59e-5` |
| `PostAct C=128 FP16 (LDPC 10it)` | `2.5 dB` (`7.81e-5`) | `3.14e-3` | `3.83e-4` |
| `PostAct C=64  FP16 (LDPC 10it)` | `3.0 dB` (`1.56e-5`) | `4.20e-3` | `4.14e-4` |
| `PostAct C=64  FP16 (LDPC 8it)` | `3.0 dB` (`7.03e-5`) | `3.42e-2` | `1.05e-3` |
| `baseline-ls-estimation` (20it) | `5.5 dB` (`2.34e-5`) | `1.00e+0` | `1.00e+0` |

![BLER Comparison with 95% Wilson CIs](results/bler_comparison_ci.png)
![BER Comparison](results/ber_comparison.png)

---

## Repository Structure

```text
nn-6g/
├── src/nn_6g/
│   ├── config.py                # 5G NR grid (deterministic pilot_seed=42), CDL & E2ESystem builders
│   ├── utils.py                 # Seeding (Py/NumPy/Torch/Sionna), GPU telemetry, CUDA-event timing & Wilson CIs
│   ├── models/
│   │   ├── postact_bn.py        # Track B: PostActBNReceiver, pilot features & BN folding
│   │   └── frozen_triton.py     # Track A: stock NeuralReceiver, FP16 & Triton-fused variants
│   ├── kernels/
│   │   └── triton_ln.py         # 2-pass Triton LN+ReLU & ResidualAdd+LN+ReLU kernels
│   └── pipeline.py              # Static GPU DEMAP_IDX extraction & UnifiedChain
├── scripts/
│   ├── train_postact.py         # 30k-step AMP + CosineAnnealingLR training CLI
│   ├── eval_bler_ood.py         # Parity, 13-scenario OOD BMD & BLER/BER sweep with 95% Wilson CIs
│   ├── run_ablations.py         # Multi-seed progressive robustness ablations
│   ├── bench_latency.py         # Incremental RX, matched LDPC & UnifiedChain GPU benchmarks
│   ├── repro_cudnn_cliff.py     # Zero-Sionna PyTorch/cuDNN NCHW vs NHWC conv repro + profiler
│   ├── plot_results.py          # Standalone BLER (with CIs) & BER figure generator
│   ├── aggregate_gpu_results.py # Cross-GPU latency table aggregator
│   └── run_all.py               # Single-command end-to-end verification runner
├── tests/                       # Pytest correctness, parity, extreme-SNR & CUDA Graph tests
├── results/
│   ├── bler_comparison_ci.png   # Verified 30k BLER plot with 95% Wilson error bars
│   ├── ber_comparison.png       # Verified 30k BER plot
│   ├── benchmark_summary.json   # Structured latency, ablation, OOD BMD & BLER summary
│   └── logs/                    # Raw JSON logs (latency, eval, ablations, cuDNN repro)
└── notebooks/
    ├── kaggle_2xt4_remaining.ipynb  # Kaggle 2x T4 parallel train + eval notebook
    └── archive/                     # Original Colab notebooks preserved for provenance
```

---

## Quick Start

```bash
pip install -e ".[sionna,dev]"

# Run unit & parity tests (CUDA/Triton/Sionna tests auto-skip if unavailable)
pytest -v

# Reproduce the cuDNN NCHW vs NHWC conv behavior on T4
python scripts/repro_cudnn_cliff.py

# Train PostActBNReceiver (C=64 and C=128, 30k steps, deterministic seed=42)
python scripts/train_postact.py --channels 64 128 --steps 30000 --batch-size 128 --seed 42

# Evaluate FP32/FP16 parity, 13-scenario OOD BMD & BLER/BER curves + regenerate figures
python scripts/eval_bler_ood.py \
  --c64-ckpt checkpoints/postact_c64_30000_fp32.pt \
  --c128-ckpt checkpoints/postact_c128_30000_fp32.pt \
  --extended-ood --ldpc-iters 8 10 20 50 --max-mc-iter 1000
python scripts/plot_results.py

# Run multi-seed progressive robustness ablations
python scripts/run_ablations.py --seeds 0 1 2 --steps 3000

# Benchmark incremental RX, LDPC & UnifiedChain GPU latency
python scripts/bench_latency.py --burn-in --batches 1 8 32 64 --runs 150 --repeats 3 \
  --c64-ckpt checkpoints/postact_c64_30000_fp32.pt \
  --c128-ckpt checkpoints/postact_c128_30000_fp32.pt
```
