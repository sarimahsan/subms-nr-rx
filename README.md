# ~0.2 ms Neural Receiver and Compiled LDPC Decoder for 5G NR on a Tesla T4 (`nn-6g`)

GPU systems optimization and architectural redesign of [NVIDIA Sionna](https://github.com/NVlabs/sionna)'s 5G NR OFDM neural receiver (`tutorials/phy/Neural_Receiver.ipynb`) and `LDPC5GDecoder` pipeline on **NVIDIA Tesla T4 (`SM_75`)**. *(All latency measurements are Tesla T4-scoped; multi-GPU L4/A100 validation is tracked as future work.)*

- **Waveform:** 5G NR 30 kHz SCS (`0.50 ms` slot duration), 14 OFDM symbols, 128 subcarriers, QPSK, rate-1/2 5G LDPC, 1×2 SIMO uplink over 3GPP CDL-C (`10 m/s`, `100 ns` delay spread, deterministic `pilot_seed=42`).
- **Headline Result (Tesla T4):**
  - **Receiver-only latency & throughput:** `PostActBNReceiver (C=64, Folded FP16 NHWC + CUDA Graph)` runs in **`0.21 ± 0.01 ms` (`B=1`, `~17.5–23.7×` vs stock `C=128` eager across T4 clock states; `17.5–18.0×` in boosted repeats 2–3)** — fitting inside a `0.50 ms` 30 kHz slot budget — and **`0.80 ± 0.04 ms` (`B=8`, `13.9×`, `10,087 slots/s` throughput)**.
  - **End-to-end `UnifiedChain` (`RX + Static GPU Demapper + Compiled LDPC5GDecoder`):** **`0.82 ± 0.02 ms` (`8it`) / `1.20 ± 0.01 ms` (`20it`)** at `B=1` (`1.50 ± 0.07 ms` / `1.85 ± 0.30 ms` at `B=8`). The full pipeline is **not yet sub-`0.50 ms`** at `B=1`; because RX is only `0.21 ms` (~18–25% of total time), **LDPC decoding is the next optimization bottleneck**.
  - **OOD Robustness & High-SNR Coded BLER:** Against a fair 30k per-sample-SNR stock baseline, 3-seed 30k `PostAct-BN` improves OOD delay-spread BMD on `DS-300ns` (`0.7620` → **`0.8266 ± 0.0001`**, `+0.065`) and `DS-400ns` (`0.7079` → **`0.8161 ± 0.0002`**, `+0.108`), and removes the stock model's `1–4e-4` coded BLER floor within the tested range (`BLER ≤ 1e-4` at **`1.0 dB`** vs **`3.0 dB`** for fair 30k stock and **`5.5 dB`** for LS/LMMSE; within `0.5 dB` of Perfect-CSI).

---

## Key Engineering & ML Findings

1. **Hardware–Accuracy Co-Design (`PostActBNReceiver`, `src/nn_6g/models/postact_bn.py`):**
   - **Controlled 3-Seed Ablations (`results/logs/ablations_multiseed.json`, 3k steps) + 3-Seed 30k Evaluation (`results/logs/eval_30k_fair_and_multiseed.json`):**
     - Fixing Sionna's scalar-per-batch `ebno_db` bug to per-sample `ebno_db` (upstream PR fixing [NVlabs/sionna#1228](https://github.com/NVlabs/sionna/issues/1228)) lifts 3k `DS-300ns` from `0.5421 → 0.6894` (`+0.147`) and 30k `DS-300ns` from `0.6659 → 0.7620` (`+0.096`).
     - Adding explicit pilot channels *alone* to spatial Full-LayerNorm does **not** fix OOD delay-spread collapse (`DS-300ns = 0.6942`, `DS-400ns = 0.6372` at 3k).
     - Switching to the **PostAct-BN architecture** (`Conv -> BN -> ReLU`, linear skip path, 100% folded into `Conv2d` via `fuse_conv_bn_eval` + 3 static pilot channels + per-sample AGC) delivers the decisive OOD gain: at 3k, `DS-300ns` jumps `0.6942 → 0.7886` (`+0.094`, std drops `4.7×`) and `DS-400ns` jumps `0.6372 → 0.7799` (`+0.143`); at 30k against the fair per-sample-SNR stock baseline, `DS-300ns` improves `0.7620 → 0.8266 ± 0.0001` (`+0.065`) and `DS-400ns` `0.7079 → 0.8161 ± 0.0002` (`+0.108`).
     - **Why 30k 3-seed std is tiny (`≤ 0.0002`):** Each seed (`0, 1, 42`) is an **independent 30,000-step training run** (distinct weight initialization and training data order). Whereas 3k runs (`std 0.003–0.007`) are mid-convergence, all three 30k runs converge tightly under `CosineAnnealingLR(1e-3 -> 1e-5)` and are evaluated on identical fixed `test_seed=2026` batches (1,024 slots/scenario), eliminating eval-set variance between seeds. `C=128` consistently edges out `C=64` by `+0.0022` to `+0.0036` BMD while `C=64` runs `2×–3×` faster.
     - **Reconciling ID BMD vs. Coded BLER (OOD & Tail Robustness, Not Average ID Accuracy):** On average in-distribution BMD (`ID-CDL-C` at `2.0 dB`), the fair 30k stock `C=128` model slightly beats PostAct (`0.8496` vs `0.8461`), and it also has lower BLER in the low-SNR waterfall (`−1.5 dB`: `5.92e-2` vs `1.25e-1`). However, above `−0.5 dB`, the fair stock model flattens into a `1.3e-4–3.8e-4` error floor from rare deep-fade slots (reaching `BLER ≤ 1e-4` only at `3.0 dB`), whereas PostAct-BN + AGC drops cleanly to `6.25e-5` (`C=128`) and `8.59e-5` (`C=64`) at `1.0 dB` (up to `128,000` blocks per point on a `0.5 dB` grid). Thus, the main accuracy wins are **OOD robustness** and **removing the high-SNR tail error floor within the tested range**, not average in-distribution BMD.
   - **Negligible FP16 Quantization Impact:** Folded FP16 matches unfolded FP32 to 5 decimal places on 13/13 OOD scenarios for `C=128` (`rel_diff = 0.12%`) and 11/13 for `C=64` (`rel_diff = 0.25%`, max BMD diff `0.00001`), with identical `BLER = 8.59e-5` at `1.0 dB` (no loss within the `0.5 dB` evaluation grid resolution).

2. **Track A — Frozen-Weight Drop-In Optimization (`src/nn_6g/kernels/triton_ln.py`, `src/nn_6g/models/frozen_triton.py`):**
   - Stock `nn.LayerNorm([128, 14, 128])` normalizes `229,376` elements per sample with only `B` thread blocks, starving T4's 40 SMs and holding `3.67M` affine params (76% of the model).
   - A **2-pass tiled Triton kernel** (`ResidualAdd + LayerNorm + ReLU`) paired with FP16 `NHWC` and `torch.cuda.CUDAGraph` cuts stock eager latency from `4.93 ± 1.63 ms → 0.49 ± 0.02 ms` (`B=1`, `~8–10×`) and `11.03 ± 0.29 ms → 2.54 ± 0.13 ms` (`B=8`, `4.3×`) with zero retraining.

3. **True End-to-End `UnifiedChain` (`RX + Static GPU Demapper + Compiled LDPC5GDecoder`, `src/nn_6g/pipeline.py`):**
   - Pre-extracting static GPU gather indices (`DEMAP_IDX`) eliminates `ResourceGridDemapper`'s lazy CPU NumPy overhead (verified bit-exact via `torch.equal`), enabling full-graph compilation of `UnifiedChain`.
   - Apples-to-apples compiled `LDPC5GDecoder` (`boxplus-phi`, 20 iters) achieves **`29.6×`** at `B=1` (`23.29 → 0.79 ms`) and **`14.0×`** at `B=8` (`17.50 → 1.25 ms`); combining compilation with `8it` reaches **`52.4×`** (`0.44 ms`, `B=1`).

4. **Deterministic Pilot Seeding & cuDNN Layout Notes:**
   - Fixed a Sionna 2.x cross-process pitfall where `ResourceGrid(pilot_pattern="kronecker")` draws unseeded random QPSK pilots across train/eval calls; `build_sionna_components()` now fixes `pilot_seed=42` without perturbing caller RNG.
   - Verified on cuDNN `92400` ([`cudnn_repro_tesla_t4_cudnn92400.json`](results/logs/cudnn_repro_tesla_t4_cudnn92400.json)) that `B=8` `NCHW` FP32 runs cleanly at `1.01 ms` (`NHWC + FP16`: `0.30 ms`). A `203.74 ms` cliff was observed in an earlier cuDNN `92900` session (`benchmark=True`); controlled wheel-swap + `benchmark=False` logging on `92900` remains open before filing upstream.

---

## Verified Benchmark & Accuracy Results (Tesla T4)

### Incremental RX & End-to-End `UnifiedChain` Latency (3-Repeat `mean ± std`, [latency_tesla_t4.json](results/logs/latency_tesla_t4.json))
*(Shared-cloud T4 SM clocks varied `780–1110 MHz` across repeats. In `latency_tesla_t4.json`, stock `B=1` eager measured `7.23 ms` in Rep 1 and `3.79 / 3.77 ms` in boosted Reps 2–3, giving `~17.5–18.0×` in boosted steady-state repeats and `23.7×` on the 3-repeat mean — note that Step 6 also reduces channel width from `C=128` to `C=64`. At `B=8`, `UnifiedChain` `p50` varies with T4 clocks — e.g., `10it` vs `20it` overlap within `±0.30 ms` — while `p95` stays ordered: `2.25` vs `2.96 ms`.)*

| Configuration | `B=1` `p50` (`p95`) | `B=8` `p50` (`p95`) | `B=32` `p50` | `B=64` `p50` | Speedup vs Stock (`B=1` / `B=8`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_stock_fp32_nchw_eager` (`C=128`) | `4.93 ± 1.63` (`5.09 ± 1.62`) | `11.03 ± 0.29` (`11.41 ± 0.53`) | `30.30 ± 2.02` | `61.27 ± 5.89` | `1.0× / 1.0×` |
| `02_stock_fp16_nhwc_eager` (`C=128`) | `3.82 ± 0.09` (`4.47 ± 0.46`) | `7.14 ± 0.20` (`7.48 ± 0.34`) | `20.04 ± 1.27` | `37.19 ± 2.37` | `1.3× / 1.5×` |
| `03_triton_fused_fp16_nhwc_eager` (`C=128`) | `2.87 ± 0.37` (`3.76 ± 0.66`) | `2.99 ± 0.26` (`3.81 ± 0.40`) | `11.03 ± 0.93` | `21.31 ± 1.65` | `1.7× / 3.7×` |
| `04_triton_fused_fp16_nhwc_cudagraph` (Track A, `C=128`) | `0.49 ± 0.02` (`0.50 ± 0.02`) | `2.54 ± 0.13` (`2.58 ± 0.11`) | `10.86 ± 0.86` | `20.86 ± 1.28` | `~8–10× / 4.3×` |
| `05_postact_bn_c128_folded_fp16_cudagraph` (Track B1, `C=128`) | `0.40 ± 0.01` (`0.43 ± 0.01`) | `2.30 ± 0.07` (`2.32 ± 0.08`) | `9.47 ± 0.50` | `18.26 ± 0.82` | `~10–12× / 4.8×` |
| `06_postact_bn_c64_folded_fp16_cudagraph` (Track B2, `C=64`) | **`0.21 ± 0.01`** (`0.25 ± 0.02`) | **`0.80 ± 0.04`** (`0.83 ± 0.05`) | **`3.53 ± 0.10`** | **`6.87 ± 0.17`** | **`~17.5–23.7× / 13.9×`** |
| **`UnifiedChain`: `PostAct C=64 + LDPC(8it)`** | **`0.82 ± 0.02`** (`0.88 ± 0.01`) | **`1.50 ± 0.07`** (`2.06 ± 0.03`) | `3.95 ± 0.02` | `7.70 ± 0.05` | — |
| **`UnifiedChain`: `PostAct C=64 + LDPC(10it)`** | `0.94 ± 0.04` (`1.03 ± 0.05`) | `1.92 ± 0.33` (`2.25 ± 0.03`) | `4.21 ± 0.02` | `8.21 ± 0.03` | — |
| **`UnifiedChain`: `PostAct C=64 + LDPC(20it)`** | `1.20 ± 0.01` (`1.28 ± 0.05`) | `1.85 ± 0.30` (`2.96 ± 0.01`) | `5.51 ± 0.03` | `10.96 ± 0.09` | — |
| **`UnifiedChain`: `PostAct C=128 + LDPC(10it)`** | `1.36 ± 0.01` (`1.42 ± 0.01`) | `2.50 ± 0.05` (`3.84 ± 0.02`) | `9.70 ± 0.26` | `19.15 ± 0.50` | — |
| **`UnifiedChain`: `PostAct C=128 + LDPC(20it)`** | `1.63 ± 0.11` (`1.77 ± 0.02`) | `2.85 ± 0.01` (`4.41 ± 0.32`) | `10.62 ± 0.09` | `21.40 ± 0.55` | — |

### Controlled 3-Seed Robustness Ablations (3,000 steps, `mean ± std`, [ablations_multiseed.json](results/logs/ablations_multiseed.json))

| Variant | `ID-CDL-C` | `Speed-60ms` | `DS-300ns` | `DS-400ns` | `CDL-B` | `CDL-D` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `stock_scalar_snr` | `0.7320 ± 0.0013` | `0.7126 ± 0.0011` | `0.5421 ± 0.0266` | `0.4614 ± 0.0458` | `0.6611 ± 0.0054` | `0.7572 ± 0.0066` |
| 2. `stock_persample_snr` *(fair baseline)* | `0.8030 ± 0.0071` | `0.7853 ± 0.0064` | `0.6894 ± 0.0123` | `0.6282 ± 0.0223` | `0.7305 ± 0.0056` | `0.7748 ± 0.0057` |
| 3. `stock_persample_agc` | `0.8076 ± 0.0008` | `0.7902 ± 0.0004` | `0.6963 ± 0.0223` | `0.6399 ± 0.0367` | `0.7357 ± 0.0034` | `0.7662 ± 0.0023` |
| 4. `stock_persample_agc_pilots` | `0.7769 ± 0.0155` | `0.7599 ± 0.0168` | `0.6942 ± 0.0169` | `0.6372 ± 0.0127` | `0.7157 ± 0.0120` | `0.7738 ± 0.0058` |
| 5. **`postact_bn_c128`** *(PostAct-BN arch)* | **`0.8125 ± 0.0032`** | **`0.8080 ± 0.0030`** | **`0.7886 ± 0.0036`** | **`0.7799 ± 0.0036`** | **`0.7907 ± 0.0035`** | **`0.8281 ± 0.0018`** |
| 6. **`postact_bn_c64`** *(PostAct-BN arch)* | `0.7927 ± 0.0079` | `0.7889 ± 0.0078` | `0.7708 ± 0.0072` | `0.7625 ± 0.0072` | `0.7737 ± 0.0067` | `0.8176 ± 0.0037` |

### 30k-Step Fair Stock Baseline vs. 3-Seed 30k PostAct-BN ([eval_30k_fair_and_multiseed.json](results/logs/eval_30k_fair_and_multiseed.json) & [eval_bler_ber_ood.json](results/logs/eval_bler_ber_ood.json))

| Model (30k) | `ID-CDL-C` | `Speed-60ms` | `DS-300ns` | `DS-400ns` | `CDL-B` | `CDL-D` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock Pretrained (`neural_receiver_weights`) | `0.8463` | `0.8250` | `0.6659` | `0.5903` | `0.7772` | `0.7810` |
| **Fair 30k Stock (`stock_persample_snr`)** | **`0.8496`** | `0.8289` | `0.7620` | `0.7079` | `0.7866` | `0.8070` |
| **`PostAct C=64` (3 independent 30k seeds, FP16)** | `0.8435 ± 0.0001` | `0.8390 ± 0.0001` | `0.8234 ± 0.0001` | `0.8127 ± 0.0002` | `0.8161 ± 0.0002` | `0.8394 ± 0.0001` |
| **`PostAct C=128` (3 independent 30k seeds, FP16)** | `0.8461 ± 0.0001` | **`0.8408 ± 0.0002`** | **`0.8266 ± 0.0001`** | **`0.8161 ± 0.0002`** | **`0.8197 ± 0.0002`** | **`0.8416 ± 0.0001`** |

| System (`0.5 dB` evaluation grid) | `Eb/N0` for `BLER ≤ 1e-4` | BLER @ `−1.5 dB` | BLER @ `0.0 dB` | BLER @ `1.0 dB` |
| :--- | :---: | :---: | :---: | :---: |
| `baseline-perfect-csi` (20it, oracle) | `0.5 dB` (`7.81e-5`) | `2.46e-2` | `2.11e-4` | `0` |
| **`PostAct C=128 FP16 (LDPC 50it)`** | **`0.5 dB`** (`9.38e-5`) | — | **`1.95e-4`** | **`0`** |
| **`PostAct C=128 FP16 (LDPC 20it)`** | **`1.0 dB`** (`6.25e-5`) | `1.25e-1` | `4.69e-4` | `6.25e-5` |
| **`PostAct C=64  FP16 (LDPC 20it)`** | **`1.0 dB`** (`8.59e-5`) | `1.64e-1` | `5.86e-4` | `8.59e-5` |
| **`PostAct C=64  FP32 (LDPC 20it)`** | **`1.0 dB`** (`8.59e-5`) | — | `5.78e-4` | `8.59e-5` |
| `PostAct C=128 FP16 (LDPC 10it)` | `2.5 dB` (`7.81e-5`) | — | `3.14e-3` | `3.83e-4` |
| `PostAct C=64  FP16 (LDPC 10it)` | `3.0 dB` (`1.56e-5`) | — | `4.20e-3` | `4.14e-4` |
| `PostAct C=64  FP16 (LDPC 8it)` | `3.0 dB` (`7.03e-5`) | — | `3.42e-2` | `1.05e-3` |
| **Fair 30k Stock (`stock_persample_snr`, 20it)** | `3.0 dB` (`5.47e-5`) | `5.92e-2` | `1.30e-3` | `3.75e-4` |
| Stock Pretrained (`neural_receiver_weights`, 20it) | `3.0 dB` (`6.25e-5`) | `7.89e-2` | `1.30e-3` | `3.59e-4` |
| `baseline-ls-estimation` (20it) | `5.5 dB` (`2.34e-5`) | `1.00e+0` | `1.00e+0` | `1.00e+0` |

![BLER Comparison with 95% Wilson CIs](results/bler_comparison_ci.png)
![BER Comparison](results/ber_comparison.png)

---

## Quick Start

```bash
pip install -e ".[sionna,dev]"

# Run unit & parity tests (CUDA/Triton/Sionna tests auto-skip if unavailable)
pytest -v

# Train PostActBNReceiver (C=64 and C=128, 30k steps) across all 3 seeds (0, 1, 42)
for s in 0 1 42; do
  python scripts/train_postact.py --channels 64 128 --steps 30000 --batch-size 128 --seed $s --out-dir checkpoints/seed$s
done

# Evaluate FP32/FP16 parity, 13-scenario OOD BMD & BLER/BER curves + regenerate figures
python scripts/eval_bler_ood.py \
  --c64-ckpt checkpoints/postact_c64_30000_fp32.pt \
  --c128-ckpt checkpoints/postact_c128_30000_fp32.pt \
  --stock-ckpt neural_receiver_weights \
  --extended-ood --ldpc-iters 8 10 20 50 --max-mc-iter 1000
python scripts/plot_results.py

# Run multi-seed progressive robustness ablations
python scripts/run_ablations.py --seeds 0 1 2 --steps 3000

# Benchmark incremental RX, LDPC & UnifiedChain GPU latency
python scripts/bench_latency.py --burn-in --batches 1 8 32 64 --runs 150 --repeats 3 \
  --c64-ckpt checkpoints/postact_c64_30000_fp32.pt \
  --c128-ckpt checkpoints/postact_c128_30000_fp32.pt
```

---

## Attribution & License

Built on top of [NVIDIA Sionna](https://github.com/NVlabs/sionna) (Apache-2.0), specifically extending the 5G NR OFDM neural receiver tutorial (`tutorials/phy/Neural_Receiver.ipynb`). Released under the [Apache-2.0 License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
