# Sub-0.5 ms 5G NR OFDM Neural Receiver & LDPC5GDecoder (`nn-6g`)

Real-time GPU systems optimization and architectural redesign of NVIDIA Sionna's 5G NR OFDM neural receiver (`tutorials/phy/Neural_Receiver.ipynb`) and `LDPC5GDecoder` pipeline on **NVIDIA Tesla T4 (`SM_75`)** (PyTorch `2.14.1+cu130`, cuDNN `9.29` / `92900`).

- **Waveform:** 5G NR 30 kHz SCS (`0.50 ms` slot budget), 14 OFDM symbols, 128 subcarriers, QPSK, rate-1/2 5G LDPC, 1×2 SIMO uplink over 3GPP CDL-C (`10 m/s`, `100 ns` delay spread).
- **Headline Result:** `PostActBNReceiver (C=64, Folded FP16 NHWC)` runs in **`0.18 ms` (`B=1` boosted) / `0.80 ms` (`B=8`, 10,032 slots/s)**, beats stock Sionna's `C=128` neural receiver by **~1.0 dB at `BLER = 1e-4`** (`1.5 dB` vs `2.5 dB`), and eliminates the stock model's OOD delay-spread collapse (`+0.184` bit BMD at `300 ns`).

---

## Key Engineering Findings

1. **Root-Caused & Eliminated the `1.6 s` cuDNN `92900` Cliff (`scripts/repro_cudnn_cliff.py`):**
   - Stock `nn.Conv2d(128, 128, 3, padding=1)` in FP32 `NCHW` on `(8, 128, 14, 128)` hit `203.74 ms/conv` (`1,620.58 ms` total RX) at `B=8` and `1,406.61 ms` at `B=16` because cuDNN `9.29` silently dispatched a `256×256` FFT path even with `cudnn.benchmark = True`.
   - Switching to `NHWC` (`channels_last`) dropped FP32 conv to `0.843 ms` and **FP16 Tensor Cores (`NHWC`) to `0.236 ms`** (~863× faster).

2. **Track A — Frozen-Weight Drop-In Optimization (`src/nn_6g/kernels/triton_ln.py`, `src/nn_6g/models/frozen_triton.py`):**
   - Stock `nn.LayerNorm([128, 14, 128])` normalizes `229,376` elements per sample with only `B` thread blocks, starving T4's 40 SMs and holding `3.67M` affine params (76% of the model).
   - Built a **2-pass tiled Triton kernel** (`224×1024` tiles, fusing `ResidualAdd + LayerNorm + ReLU`) paired with FP16 `NHWC` and `torch.cuda.CUDAGraph`: **`0.50 ms` pure GPU / `0.69 ms` warm single-replay (`B=1`)**, **`2.72 ms` (`B=8`)**, max abs LLR diff `0.00180` vs FP32.

3. **Track B — `PostActBNReceiver` Redesign (`src/nn_6g/models/postact_bn.py`):**
   - **Discovery:** Spatial `LayerNorm` was acting as an implicit positional encoding for pilot locations, causing a `-0.136` bit BMD collapse when delay spread tripled (`100 ns -> 300 ns`). Also fixed the stock tutorial bug where `ebno_db` was sampled as a single scalar `torch.empty(1)` per batch instead of per example (`torch.empty(batch_size)`).
   - **Design:** Post-activation residual blocks (`Conv -> BN -> ReLU`, linear skip path) so 100% of `BatchNorm2d` layers fold into `Conv2d` (`fuse_conv_bn_eval`); **3 static pilot channels** (`pilots.real`, `pilots.imag`, `pilot_mask`) expanding input from 5 to 8 channels (Tensor Core aligned); per-sample FP32 AGC (`y * rsqrt(1 + no)`) + `log10(no)`; FP16 `NHWC` convs; FP32 output LLRs.
   - **30k-Step Training:** `bs=128`, AMP + `GradScaler` (`8` overflow skips for `C=64`, `7` for `C=128` over 30k steps), `CosineAnnealingLR` (`1e-3 -> 1e-5`). Folded FP16 parity vs unfolded FP32: `0.0212` max abs diff (`C=64`, scale `11.77`, `0.18%`) and `0.0119` (`C=128`, scale `8.97`, `0.13%`).

4. **`LDPC5GDecoder` & TorchDynamo `ResourceGridDemapper` Fix (`src/nn_6g/pipeline.py`):**
   - Eager `LDPC5GDecoder` took `26.91 ms` (`B=1`) / `32.55 ms` (`B=8`) due to Python launch overhead (PCIe H2D+D2H is only `0.06–0.11 ms`). Under `torch.compile(mode="reduce-overhead")`, `boxplus-phi` dropped to **`0.69 / 0.44 / 0.32 ms`** (`B=1`, `iter=20/10/8`) and **`1.66 / 0.85 / 0.69 ms`** (`B=8`) — running **~1.5× faster** than compiled `minsum`.
   - Pre-extracting static GPU gather indices (`DEMAP_IDX`) eliminates `ResourceGridDemapper`'s lazy `torch.from_numpy` call (verified bit-exact via `torch.equal`), enabling full-graph compilation of `UnifiedChain`.

---

## Verified Benchmark & Accuracy Results (Tesla T4)

### Latency & Throughput

| Configuration | `B=1` RX | `B=8` RX | Peak RX Throughput | LDPC (`B=1` / `B=8`) | Est. Total GPU (`B=1` / `B=8`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stock Sionna (FP32 Eager)** | `3.85 ms` | `1,620.58 ms` | ~260 slots/s | `26.91 / 32.55 ms` (Eager 20it) | `30.76 / 1,653.13 ms` |
| **Track A: Frozen `C=128` (Triton + CUDAGraph)** | `0.50–0.69 ms` | `2.72 ms` | `2,960 slots/s` | `0.69 / 1.66 ms` (20it) | `~1.19–1.38 / 4.38 ms` |
| **Track B1: 30k `PostAct C=128` (Folded FP16)** | **`0.42 ms`** (`p99 0.44`) | `2.44 ms` | `3,514 slots/s` | `0.44–0.69 / 0.85–1.66 ms` | `~0.86–1.11 / 3.29–4.10 ms` |
| **Track B2: 30k `PostAct C=64` (Folded FP16)** | **`0.18 ms`** (`p99 0.19`) | **`0.80 ms`** | **`10,032 slots/s`** | `0.32–0.69 / 0.69–1.66 ms` | **`~0.50–0.87 / 1.49–2.46 ms`** |

*(At `B=1`, `C=64` measures `0.18 ms` at boosted clocks and `0.43 ms` before T4 leaves idle P-state.)*

### 6-Scenario ID & OOD Stress Test (BMD Rate, Higher is Better)

| Scenario | Stock `C=128` *(1.5k)* | `PostAct C=64` *(1.5k)* | `PostAct C=128` *(1.5k)* | `PostAct C=64` *(30k FP16)* | `PostAct C=128` *(30k FP16)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ID-CDL-C` (10 m/s, 100 ns, 2 dB)** | `0.777` | `0.764` | `0.811` | `0.8439` | **`0.8451`** |
| **`Speed-30ms` (30 m/s)** | `0.773` | `0.778` | `0.808` | **`0.8430`** | `0.8427` |
| **`DS-300ns` (300 ns)** | `0.641` | `0.739` | `0.791` | **`0.8253`** | `0.8212` |
| **`CDL-A` (unseen profile)** | `0.791` | `0.787` | `0.823` | `0.8471` | **`0.8498`** |
| **`SNR-m5dB` (-5 dB)** | `0.249` | `0.247` | `0.265` | `0.3193` | **`0.3260`** |
| **`SNR-p12dB` (+12 dB)** | `0.982` | `0.965` | `0.999` | **`1.0000`** | **`1.0000`** |

### End-to-End BLER (`CDL-C`, `10 m/s`, `100 ns`)

| System | `Eb/N0` for `BLER < 1e-4` | BLER @ `0.0 dB` | BLER @ `1.0 dB` |
| :--- | :---: | :---: | :---: |
| `baseline-perfect-csi` | `1.0 dB` (`1.56e-5`) | `1.41e-4` | `1.56e-5` |
| `PostAct C=128 FP16 (LDPC 20it)` | **`1.0 dB`** (`7.03e-5`) | `5.16e-4` | `7.03e-5` |
| `PostAct C=64  FP16 (LDPC 20it)` | **`1.5 dB`** (`2.34e-5`) | `5.55e-4` | `1.33e-4` |
| `PostAct C=128 FP16 (LDPC 10it)` | `2.5 dB` (`0` err) | `3.40e-3` | `3.75e-4` |
| `PostAct C=64  FP16 (LDPC 10it)` | `2.5 dB` (`6.25e-5`) | `4.22e-3` | `6.09e-4` |
| Stock `neural-receiver` (LDPC 20it) | `2.5 dB` (`8.59e-5`) | `1.42e-3` | `3.13e-4` |
| `PostAct C=64  FP16 (LDPC 8it)` | `3.5 dB` (`3.91e-5`) | `3.40e-2` | `1.12e-3` |
| `baseline-ls-estimation` | `5.5 dB` (`2.34e-5`) | `1.00e+0` | `1.00e+0` |

![BLER Comparison](results/bler_comparison_30k.png)

---

## Repository Structure

```text
nn-6g/
├── src/nn_6g/
│   ├── config.py                # 5G NR grid, CDL channel & E2ESystem builders
│   ├── models/
│   │   ├── postact_bn.py        # Track B: PostActBNReceiver, pilot features & BN folding
│   │   └── frozen_triton.py     # Track A: stock NeuralReceiver, FP16 & Triton-fused variants
│   ├── kernels/
│   │   └── triton_ln.py         # 2-pass Triton LN+ReLU & ResidualAdd+LN+ReLU kernels
│   └── pipeline.py              # Static GPU DEMAP_IDX extraction & UnifiedChain
├── scripts/
│   ├── train_postact.py         # 30k-step AMP + CosineAnnealingLR training CLI
│   ├── eval_bler_ood.py         # Parity, 6-scenario OOD BMD & sim_ber BLER sweep
│   ├── bench_latency.py         # Raw CUDAGraph RX-only + UnifiedChain benchmarks
│   └── repro_cudnn_cliff.py     # Minimal PyTorch/cuDNN 92900 NCHW FP32 FFT cliff repro
├── tests/
│   ├── test_models.py           # Shapes, BN-folding exactness, FP32 vs FP16 parity
│   ├── test_demapper_parity.py  # Bit-exact DEMAP_IDX vs ResourceGridDemapper
│   └── test_triton_ln.py        # CUDA/Triton kernel & fused receiver parity
├── results/
│   ├── bler_comparison_30k.png  # Extracted BLER plot from verified 30k evaluation
│   └── benchmark_summary.json   # Structured latency, OOD BMD & BLER data
└── notebooks/archive/           # Original Colab notebooks preserved for provenance
```

---

## Quick Start

```bash
pip install -e ".[sionna,dev]"

# Run unit & parity tests (CUDA/Triton/Sionna tests auto-skip if unavailable)
pytest -v

# Reproduce the cuDNN 92900 FP32 NCHW FFT cliff on T4
python scripts/repro_cudnn_cliff.py

# Train PostActBNReceiver (C=64 and C=128, 30k steps)
python scripts/train_postact.py --channels 64 128 --steps 30000 --batch-size 128

# Evaluate OOD BMD + BLER curves
python scripts/eval_bler_ood.py \
  --c64-ckpt checkpoints/postact_c64_30000_fp32.pt \
  --c128-ckpt checkpoints/postact_c128_30000_fp32.pt

# Benchmark Raw CUDAGraph RX-only & UnifiedChain GPU latency
python scripts/bench_latency.py --burn-in \
  --c64-ckpt checkpoints/postact_c64_30000_fp32.pt \
  --c128-ckpt checkpoints/postact_c128_30000_fp32.pt
```
