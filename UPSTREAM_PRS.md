# Upstream PRs & Fix Tracker

Tracks upstream pull requests raised, local bug fixes landed, and candidate upstream issues pending verification.

---

## 1. Upstream PRs Raised

### NVlabs/sionna — `tutorials/phy/Neural_Receiver.ipynb` (Fixes [#1228](https://github.com/NVlabs/sionna/issues/1228))
- **Target Repo:** `NVlabs/sionna`
- **Issue:** https://github.com/NVlabs/sionna/issues/1228
- **Status:** Opened (awaiting maintainer review)
- **Changes (minimal 3-line diff, no cell output/metadata noise):**
  1. **Per-example SNR sampling during training:** Replaced `torch.empty(1, device=device).uniform_(ebno_db_min, ebno_db_max)` with `torch.empty(training_batch_size, device=device).uniform_(ebno_db_min, ebno_db_max)` in both the single-step training cell and the main `if training:` loop. Previously `E2ESystem.forward` silently broadcast one scalar SNR across the entire mini-batch via `ebno_db.expand(batch_size)`.
  2. **Consistent `torch.compile` during evaluation:** Added `compile_mode="default"` to the neural receiver `sim_ber(...)` call under *Evaluation of the Neural Receiver*, matching `baseline-perfect-csi` and `baseline-ls-estimation`.
- **Verified 3-Seed Impact** ([`results/logs/ablations_multiseed.json`](results/logs/ablations_multiseed.json), 3,000 steps, `bs=64`, Tesla T4):

  | Scenario | Before (`scalar ebno_db`) | After (`per-sample ebno_db`) | Gain |
  | :--- | :---: | :---: | :---: |
  | `ID-CDL-C` (3-seed, 3k steps) | `0.7320 ± 0.0013` | `0.8030 ± 0.0071` | **`+0.0710`** |
  | `DS-300ns` (3-seed, 3k steps) | `0.5421 ± 0.0266` | `0.6894 ± 0.0123` | **`+0.1473`** |
  | `DS-400ns` (3-seed, 3k steps) | `0.4614 ± 0.0458` | `0.6282 ± 0.0223` | **`+0.1668`** |
  | `DS-300ns` (30k pretrained vs 30k per-sample) | `0.6659` | `0.7620` | **`+0.0961`** |
  | `DS-400ns` (30k pretrained vs 30k per-sample) | `0.5903` | `0.7079` | **`+0.1176`** |

- **Next action:** Optional comment on the PR with the 3-seed table above.

---

## 2. Candidate Upstream Issues / PRs (Not Yet Filed)

### NVIDIA cuDNN `9.29` (`92900`) — `B=8` / `B=16` FP32 `NCHW` Conv2d Latency Cliff on T4
- **Status:** Blocked on clean repro evidence (do not file yet)
- **Observed:** `nn.Conv2d(128, 128, 3, padding=1)` on `(8, 128, 14, 128)` FP32 `NCHW` hit `203.74 ms/conv` on cuDNN `92900` vs `1.01 ms` on cuDNN `92400` ([`results/logs/cudnn_repro_tesla_t4_cudnn92400.json`](results/logs/cudnn_repro_tesla_t4_cudnn92400.json)).
- **Required before filing:**
  - [ ] Commit raw `cudnn_repro_*_cudnn92900.json` log with both `benchmark=False` and `benchmark=True` + `torch.profiler` kernel trace.
  - [ ] Swap only the cuDNN wheel on the same PyTorch/CUDA build to rule out PyTorch-side changes.
  - [ ] Test a newer cuDNN version (`>92900`) and at least one other GPU (e.g., L4/A100).

---

## 3. Local Fixes Landed (`sarimahsan/subms-nr-rx`)

| Commit | Fix | Files |
| :--- | :--- | :--- |
| `8b6e700` | Deterministic `ResourceGrid` pilot seed (`pilot_seed=42`) & Sionna RNG seeding in `set_seed()` (fixes cross-process neural receiver `BLER=1.0` pilot mismatch) | [`src/nn_6g/config.py`](src/nn_6g/config.py), [`src/nn_6g/utils.py`](src/nn_6g/utils.py), [`scripts/train_postact.py`](scripts/train_postact.py), [`scripts/eval_bler_ood.py`](scripts/eval_bler_ood.py), [`scripts/run_ablations.py`](scripts/run_ablations.py) |
| `3a9298e` | Merged verified T4 latency, 3-seed ablations, 30k BLER/BER/OOD logs, and updated docs | [`README.md`](README.md), [`VERIFICATION.md`](VERIFICATION.md), [`results/`](results/) |
