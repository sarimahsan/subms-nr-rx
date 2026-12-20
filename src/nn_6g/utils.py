"""Reproducibility, hardware telemetry, timing, and statistics utilities."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, PyTorch, and Sionna RNG seeds for deterministic experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import sionna.phy
        sionna.phy.config.seed = seed
    except ImportError:
        pass


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live SM clock, power draw, power cap, and temperature via nvidia-smi."""
    if not torch.cuda.is_available():
        return {"available": False}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,pstate",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "sm_clock": parts[1],
            "max_sm_clock": parts[2],
            "power_draw": parts[3],
            "power_limit": parts[4],
            "temperature_c": parts[5],
            "pstate": parts[6],
        }
    except Exception as exc:
        return {"error": str(exc)}


def collect_env_metadata() -> dict[str, Any]:
    """Collect GPU, PyTorch, CUDA, cuDNN, Triton, and Sionna versions for logging."""
    try:
        import triton
        triton_ver = getattr(triton, "__version__", "unknown")
    except ImportError:
        triton_ver = None

    try:
        import sionna
        sionna_ver = getattr(sionna, "__version__", "unknown")
    except ImportError:
        sionna_ver = None

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "triton": triton_ver,
        "sionna": sionna_ver,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        meta["gpu_name"] = props.name
        meta["gpu_cc"] = f"{props.major}.{props.minor}"
        meta["gpu_sm_count"] = props.multi_processor_count
        meta["gpu_mem_gb"] = round(props.total_memory / (1024**3), 2)
        meta["telemetry"] = query_gpu_telemetry()
    return meta


def time_cuda_fn(
    fn,
    runs: int = 100,
    warmup: int = 20,
) -> dict[str, float]:
    """Time a CUDA callable using CUDA events, returning warmup_ms, p50, p95, p99, mean."""
    torch.cuda.synchronize()
    t_warm0 = time.perf_counter()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    times_ms: list[float] = []
    for _ in range(runs):
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        fn()
        ev_e.record()
        ev_e.synchronize()
        times_ms.append(float(ev_s.elapsed_time(ev_e)))

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "runs": runs,
        "warmup_iters": warmup,
        "warmup_total_ms": round(warmup_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(arr.mean()), 4),
        "std_ms": round(float(arr.std()), 4),
    }


def wilson_ci(errors: np.ndarray, total: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Compute 95% Wilson score confidence interval (lower, upper) for BLER/BER points."""
    errors = np.asarray(errors, dtype=np.float64)
    total = np.maximum(np.asarray(total, dtype=np.float64), 1.0)
    p = errors / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def save_json_log(payload: dict[str, Any], path: str) -> str:
    """Write structured JSON log with parent directory creation."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
