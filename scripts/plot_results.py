#!/usr/bin/env python3
"""Section 3 & 7: Regenerate publication-grade BLER (with 95% Wilson CIs) and BER plots from raw JSON logs."""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "baseline-perfect-csi":           ("o-",  "C0"),
    "baseline-ls-estimation":         ("x--", "C1"),
    "stock-neural-receiver (20it)":   ("d-",  "C5"),
    "PostAct C=128 FP16 (LDPC 50it)": ("s-.", "C2"),
    "PostAct C=128 FP16 (LDPC 20it)": ("s-",  "C2"),
    "PostAct C=128 FP16 (LDPC 10it)": ("s:",  "C2"),
    "PostAct C=64  FP16 (LDPC 50it)": ("^-.", "C3"),
    "PostAct C=64  FP16 (LDPC 20it)": ("^-",  "C3"),
    "PostAct C=64  FP32 (LDPC 20it)": ("v--", "C6"),
    "PostAct C=64  FP16 (LDPC 10it)": ("^--", "C3"),
    "PostAct C=64  FP16 (LDPC 8it)":  ("^:",  "C4"),
}


def plot_metric(ebno_dbs: np.ndarray, curves: dict, metric: str, out_path: str, with_ci: bool = True):
    plt.figure(figsize=(10, 6))
    for label, data in curves.items():
        vals = np.asarray(data[metric], dtype=np.float64)
        mask = vals > 0
        if not mask.any():
            continue
        fmt, col = STYLES.get(label, ("o-", None))
        x = ebno_dbs[mask]
        y = vals[mask]
        if with_ci and metric == "bler" and "bler_ci95_low" in data:
            lo = np.asarray(data["bler_ci95_low"], dtype=np.float64)[mask]
            hi = np.asarray(data["bler_ci95_high"], dtype=np.float64)[mask]
            yerr = np.vstack([np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)])
            plt.errorbar(x, y, yerr=yerr, fmt=fmt, color=col, capsize=3, label=label)
        else:
            plt.semilogy(x, y, fmt, color=col, label=label)

    plt.yscale("log")
    plt.xlabel(r"$E_b/N_0$ (dB)")
    plt.ylabel(metric.upper())
    plt.title(f"5G NR OFDM Neural Receiver — {metric.upper()} vs $E_b/N_0$ (CDL-C 10 m/s, 95% Wilson CI)")
    plt.grid(which="both", alpha=0.4)
    plt.ylim((1e-5 if metric == "ber" else 1e-4, 1.0))
    plt.xlim((-3.0, 6.0))
    plt.legend(fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot BLER and BER curves from raw evaluation JSON.")
    parser.add_argument("--eval-json", type=str, default="results/logs/eval_bler_ber_ood.json")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    with open(args.eval_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    ebno_dbs = np.asarray(payload["ebno_dbs"], dtype=np.float64)
    curves = payload.get("curves", {})
    if not curves:
        print("No BLER/BER curves found in JSON.")
        return 1

    plot_metric(ebno_dbs, curves, "bler", os.path.join(args.out_dir, "bler_comparison_ci.png"), with_ci=True)
    plot_metric(ebno_dbs, curves, "ber", os.path.join(args.out_dir, "ber_comparison.png"), with_ci=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
