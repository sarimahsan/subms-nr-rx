# Reviewer Checklist Response & Evidence Map

Every item from the verification checklist is answered below with exact measured numbers, honest status (`[x]` verified, `[~]` partial, `[ ]` still open), and direct links to the raw logs, tests, and scripts in this repository. All latency claims are **Tesla T4-scoped**.

---

## 1. Correctness (a fast receiver must still be right)

- [x] **Triton fused kernel output matches the PyTorch reference (max abs/rel error, FP32 and FP16)**
  - Covered by [`tests/test_triton_ln.py`](tests/test_triton_ln.py) (`triton_ln_relu` & `triton_add_ln_relu` in FP32/FP16, tuned & untuned, plus full `TritonNeuralReceiver` end-to-end parity: `max_abs_diff = 0.001803` LLRs).
- [x] **BatchNorm-folded model matches the unfolded model in eval mode**
  - Covered by [`tests/test_models.py`](tests/test_models.py).
- [x] **FP16 vs FP32 BLER/BMD gap is negligible, with no NaN/Inf at extreme SNR (-5 and +12 dB)**
  - Covered by [`tests/test_extreme_snr_and_graphs.py`](tests/test_extreme_snr_and_graphs.py) and [`results/logs/eval_bler_ber_ood.json`](results/logs/eval_bler_ber_ood.json):
    - LLR parity: `C=64` `rel_diff = 0.25%` (`0.0253 / 9.91`); `C=128` `rel_diff = 0.12%` (`0.0127 / 10.55`).
    - OOD BMD parity across 13 scenarios (including `-5 dB` and `+12 dB`): `C=128` identical to **5 decimal places on 13/13 scenarios**; `C=64` on **11/13** (`max diff 0.00001`). Zero NaN/Inf.
    - BLER parity (`PostAct C=64, LDPC 20it`): FP32 and Folded-FP16 hit identical `BLER = 8.59e-5` at `1.0 dB` (no loss within the `0.5 dB` evaluation grid resolution).
- [x] **CUDA Graph replay gives the same outputs as eager, including after changing inputs**
  - Covered by [`tests/test_extreme_snr_and_graphs.py`](tests/test_extreme_snr_and_graphs.py) (mutates static input buffers between replays).
- [x] **Compiled LDPC decoder matches the eager decoder bit-for-bit**
  - Covered by [`tests/test_ldpc_parity.py`](tests/test_ldpc_parity.py) (`boxplus-phi`, `minsum`, `iter=8, 20`) and [`tests/test_demapper_parity.py`](tests/test_demapper_parity.py) (`DEMAP_IDX` vs `ResourceGridDemapper` bit-exact via `torch.equal`).

---

## 2. Speed claims (consistent 3-repeat `mean ± std`, Tesla T4)

All numbers below come directly from [`results/logs/latency_tesla_t4.json`](results/logs/latency_tesla_t4.json) (`Tesla T4`, `PyTorch 2.14.1+cu130`, `cuDNN 92400`, `Triton 3.8.0`, `Sionna 2.2.1`, 3 repeats with burn-in). Both `p50` and `p95` are computed as `mean ± std` across the **same 3 repeats** (so `p50 ≤ p95` everywhere).

- [x] **Timing method: CUDA events, warmup, 100+ iterations, median and p95**
  - `time_cuda_fn()` ([`src/nn_6g/utils.py`](src/nn_6g/utils.py)): CUDA events, `20` warmup iters, `150` timed iters (`30` for slow stock FP32 eager), `p50`/`p95`/`p99`/`mean`/`std` across 3 repeats.
- [x] **Speedup breakdown table, adding one change at a time** (`mean ± std` ms across 3 repeats):

  | Step | Configuration | `B=1` `p50` (`p95`) | `B=8` `p50` (`p95`) | `B=32` `p50` | `B=64` `p50` | Speedup vs Stock (`B=1` / `B=8`) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
  | 1 | `01_stock_fp32_nchw_eager` | `4.93 ± 1.63` (`5.09 ± 1.62`) | `11.03 ± 0.29` (`11.41 ± 0.53`) | `30.30 ± 2.02` | `61.27 ± 5.89` | `1.0× / 1.0×` |
  | 2 | `02_stock_fp16_nhwc_eager` | `3.82 ± 0.09` (`4.47 ± 0.46`) | `7.14 ± 0.20` (`7.48 ± 0.34`) | `20.04 ± 1.27` | `37.19 ± 2.37` | `1.3× / 1.5×` |
  | 3 | `03_triton_fused_fp16_nhwc_eager` | `2.87 ± 0.37` (`3.76 ± 0.66`) | `2.99 ± 0.26` (`3.81 ± 0.40`) | `11.03 ± 0.93` | `21.31 ± 1.65` | `1.7× / 3.7×` |
  | 4 | `04_triton_fused_fp16_nhwc_cudagraph` | `0.49 ± 0.02` (`0.50 ± 0.02`) | `2.54 ± 0.13` (`2.58 ± 0.11`) | `10.86 ± 0.86` | `20.86 ± 1.28` | `10.1× / 4.3×` |
  | 5 | `05_postact_bn_c128_folded_fp16_cudagraph` | `0.40 ± 0.01` (`0.43 ± 0.01`) | `2.30 ± 0.07` (`2.32 ± 0.08`) | `9.47 ± 0.50` | `18.26 ± 0.82` | `12.3× / 4.8×` |
  | 6 | `06_postact_bn_c64_folded_fp16_cudagraph` | **`0.21 ± 0.01`** (`0.25 ± 0.02`) | **`0.80 ± 0.04`** (`0.83 ± 0.05`) | **`3.53 ± 0.10`** | **`6.87 ± 0.17`** | **`~18–24× / 13.9×`** |

- [x] **Matching LDPC settings (replacing the earlier unverified `84×` headline)**
  - Matched `boxplus-phi`, 20 iters (Repeat 1): `B=1`: `23.29 → 0.79 ms` (**`29.6×`**); `B=8`: `17.50 → 1.25 ms` (**`14.0×`**); `B=32`: `17.56 → 2.93 ms` (**`6.0×`**); `B=64`: `40.11 → 5.82 ms` (**`6.9×`**).
  - Compilation + iteration reduction (`20it` eager → `8it` compiled): `23.29 → 0.44 ms` (**`52.4×`** at `B=1`).
- [x] **Unified end-to-end benchmark (`RX + DEMAP_IDX + compiled LDPC5GDecoder`) with repeat spread & scoped real-time claim**
  - `PostAct C=64 + LDPC(8it)`: `B=1`: `0.82 ± 0.02 ms` (`p95 0.88 ± 0.01`) | `B=8`: `1.50 ± 0.07 ms` (`p95 2.06 ± 0.03`) | `B=32`: `3.95 ± 0.02 ms` | `B=64`: `7.70 ± 0.05 ms`
  - `PostAct C=64 + LDPC(10it)`: `B=1`: `0.94 ± 0.04 ms` (`p95 1.03 ± 0.05`) | `B=8`: `1.92 ± 0.33 ms` (`p95 2.25 ± 0.03`) | `B=32`: `4.21 ± 0.02 ms` | `B=64`: `8.21 ± 0.03 ms`
  - `PostAct C=64 + LDPC(20it)`: `B=1`: `1.20 ± 0.01 ms` (`p95 1.28 ± 0.05`) | `B=8`: `1.85 ± 0.30 ms` (`p95 2.96 ± 0.01`) | `B=32`: `5.51 ± 0.03 ms` | `B=64`: `10.96 ± 0.09 ms`
  - `PostAct C=128 + LDPC(10it)`: `B=1`: `1.36 ± 0.01 ms` (`p95 1.42 ± 0.01`) | `B=8`: `2.50 ± 0.05 ms` (`p95 3.84 ± 0.02`) | `B=32`: `9.70 ± 0.26 ms` | `B=64`: `19.15 ± 0.50 ms`
  - `PostAct C=128 + LDPC(20it)`: `B=1`: `1.63 ± 0.11 ms` (`p95 1.77 ± 0.02`) | `B=8`: `2.85 ± 0.01 ms` (`p95 4.41 ± 0.32`) | `B=32`: `10.62 ± 0.09 ms` | `B=64`: `21.40 ± 0.55 ms`
  - **Real-time scoping:** Receiver alone (`0.21 ms`) is under a `0.50 ms` 30 kHz slot; the unified chain (`0.82–1.20 ms` at `B=1`) is **not** yet sub-`0.50 ms` — **LDPC decoding (~75–83% of end-to-end time) is the next optimization target.** The `B=8` `10it` vs `20it` `p50` overlap (`±0.33 / ±0.30 ms`) is due to shared-cloud T4 SM clock swings (`780–1110 MHz`), while `p95` stays ordered (`2.25` vs `2.96 ms`).
- [x] **Throughput at B=1, 8, 32, 64** — logged for every RX, LDPC, and `UnifiedChain` config.
- [x] **Compile and warmup cost reported separately** — logged in `warmup_total_ms` (`2.05 ms` CUDA Graph warmup) and `first_call_compile_ms` (`6.55–43.72 s` `torch.compile` first-call cost).

---

## 3. Communication performance

Logged in [`results/logs/eval_bler_ber_ood.json`](results/logs/eval_bler_ber_ood.json) and [`results/logs/eval_30k_fair_and_multiseed.json`](results/logs/eval_30k_fair_and_multiseed.json) (`30,000`-step checkpoints, `pilot_seed=42`).

- [x] **BLER and BER curves against SNR for stock (pretrained & fair 30k), C=64, C=128, and classical LS/LMMSE baseline**
  - `baseline-ls-estimation` (20it): `5.5 dB` (`2.34e-5`)
  - Stock Pretrained (`neural_receiver_weights`, 20it): `3.0 dB` (`6.25e-5`; `1.30e-3` @ `0 dB`, `3.59e-4` @ `1 dB`)
  - Fair 30k Stock (`stock_persample_snr`, 20it): `3.0 dB` (`5.47e-5`; `1.30e-3` @ `0 dB`, `3.75e-4` @ `1 dB`)
  - `PostAct C=64` FP16 & FP32 (`20it`): **`1.0 dB`** (`8.59e-5`) — **`2.0 dB` ahead of fair 30k stock, `4.5 dB` ahead of LS/LMMSE**
  - `PostAct C=128` FP16 (`20it` / `50it`): **`1.0 dB`** (`6.25e-5`) / **`0.5 dB`** (`9.38e-5`)
- [x] **Curves at several LDPC iteration counts (`8, 10, 20, 50`)** — logged for both `C=64` and `C=128`.
- [x] **Perfect-CSI bound as a reference curve** — `0.5 dB` (`7.81e-5`); `PostAct C=128 (50it)` matches it at `0.5 dB`.
- [x] **Monte Carlo error bars (`100+` target block errors, up to `128,000` blocks, 95% Wilson CIs)** — plotted in [`results/bler_comparison_ci.png`](results/bler_comparison_ci.png) and [`results/ber_comparison.png`](results/ber_comparison.png).

---

## 4. Robustness claims

Logged in [`results/logs/ablations_multiseed.json`](results/logs/ablations_multiseed.json) (3-seed 3k controlled ablations) and [`results/logs/eval_30k_fair_and_multiseed.json`](results/logs/eval_30k_fair_and_multiseed.json) (fair 30k stock baseline + 3-seed 30k `C=64` vs `C=128`, `seeds 0, 1, 42`).

- [x] **Progressive 3k ablations (`stock_scalar_snr → stock_persample_snr → +agc → +pilots → PostAct-BN architecture`)**
- [x] **Fair stock baseline (`stock_persample_snr`) at BOTH 3k (3-seed) and 30k steps**
- [x] **3 seeds for `C=64` vs `C=128` at BOTH 3k and 30k steps (`mean ± std`)**
- [x] **Identical test seeds & batch counts across all 13 extended OOD scenarios** (`100/200/300/400 ns`, `3/10/30/60 m/s`, CDL-A/B/C/D/E, `-5/+12 dB`)

  **30k Fair Comparison (`DS-300ns` / `DS-400ns` / `CDL-B` / `CDL-D`):**
  - Fair 30k Stock (`stock_persample_snr`): `0.7620` / `0.7079` / `0.7866` / `0.8070`
  - `PostAct C=64` (3-seed 30k FP16): `0.8234 ± 0.0001` / `0.8127 ± 0.0002` / `0.8161 ± 0.0002` / `0.8394 ± 0.0001`
  - `PostAct C=128` (3-seed 30k FP16): **`0.8266 ± 0.0001`** / **`0.8161 ± 0.0002`** / **`0.8197 ± 0.0002`** / **`0.8416 ± 0.0001`**
  - *Attribution:* We credit the full **PostAct-BN architecture** (not BatchNorm alone), and note that `C=128` consistently beats `C=64` by a small, real `+0.0022–0.0036` BMD at 30k.

---

## 5. Generality (T4-only so far; multi-GPU open)

- [ ] **Same script on L4 and A100** — **Open.** All latency claims remain **Tesla T4-scoped**.
- [~] **Triton kernels tuned vs untuned (Tesla T4 only)**
  - Logged across 3 repeats on T4 (`B=8` `triton_add_ln_relu`): untuned `0.20 ± 0.04 ms` vs autotuned `0.24 ± 0.04 ms`. Both include `num_warps=8` in the search space (`src/nn_6g/kernels/triton_ln.py`) and exclude autotune from timing via 20 warmup iters; the ~40 µs gap in eager microbenchmarking is `triton.Autotuner.__call__` Python cache-lookup overhead (which vanishes under CUDA Graph capture) within `±0.04 ms` T4 clock jitter.
- [~] **Results table with GPU as a column** — [`scripts/aggregate_gpu_results.py`](scripts/aggregate_gpu_results.py) is ready; 1 GPU (`Tesla T4`) populated.
- [x] **Clocks and power state noted, with repeat runs on shared cloud instances** — logged pre/post all 3 repeats (`780–1110 MHz`, `53.2–78.5 W`, `P0`).

---

## 6. The cuDNN 9.29 issue (downgraded to partial until 9.29 raw log is committed)

- [x] **Minimal repro (zero Sionna dependency):** [`scripts/repro_cudnn_cliff.py`](scripts/repro_cudnn_cliff.py).
- [~] **cuDNN 9.29 vs earlier and later versions:** Only the **healthy cuDNN `92400`** run has a committed raw JSON log ([`results/logs/cudnn_repro_tesla_t4_cudnn92400.json`](results/logs/cudnn_repro_tesla_t4_cudnn92400.json): `1.01 ms` at `B=8 NCHW FP32`, `benchmark=True`; `0.94 ms`, `benchmark=False`). The `203.74 ms` cuDNN `92900` figure was observed in an earlier notebook session (`benchmark=True`) and lacks a committed raw log, `benchmark=False` check, wheel-only swap on the same PyTorch build, and a newer (`>92900`) test.
- [ ] **Repro on at least one other GPU:** Open.
- [~] **Profiler evidence:** Committed for healthy `92400` (`_5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1`); **still needed on `92900`** before filing a cuDNN bug report.

---

## 7. Reproducibility and the PR

- [x] **Fixed seeds, pinned `requirements.txt`, one command to rerun every table** — `set_seed()` + `pilot_seed=42`, [`requirements.txt`](requirements.txt), [`scripts/run_all.py`](scripts/run_all.py).
- [x] **Sionna PR opened** — fixing [NVlabs/sionna#1228](https://github.com/NVlabs/sionna/issues/1228) (`per-sample ebno_db` + `compile_mode="default"` in `tutorials/phy/Neural_Receiver.ipynb`), tracked in [`UPSTREAM_PRS.md`](UPSTREAM_PRS.md) with 3-seed (3k) and 30k before/after numbers.
- [x] **Repo has raw logs and plotting scripts** — [`results/logs/`](results/logs/) + [`scripts/plot_results.py`](scripts/plot_results.py).
