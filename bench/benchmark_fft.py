import csv
import platform
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from src.config import (
    MEASURED_RUNS,
    REL_TOL,
    SAMPLE_SIZES,
    WARMUP_RUNS,
    WORKERS_LIST,
    generate_synthetic_signal,
)
from src.fft_cpu import fft_parallel, fft_sequential, relative_error

OUT_CSV = Path("results/raw/fft_cpu.csv")


def benchmark_one(fn, x, warmup=WARMUP_RUNS, runs=MEASURED_RUNS):
    for _ in range(warmup):
        fn(x)

    timings_ms = []
    last_out = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last_out = fn(x)
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)
    return timings_ms, last_out


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    machine = f"{socket.gethostname()} | {platform.system()} {platform.release()} | {platform.processor() or platform.machine()}"
    py_ver = platform.python_version()

    print("=== Lingkungan Pengukuran ===")
    print(f"Machine : {machine}")
    print(f"Python  : {py_ver}")
    print(f"NumPy   : {np.__version__}")
    print(f"SciPy   : {scipy.__version__}")
    print()

    rows = []
    for n in SAMPLE_SIZES:
        x = generate_synthetic_signal(n)

        # Baseline NumPy (sekuensial)
        times_seq, y_ref = benchmark_one(fft_sequential, x)
        for run_idx, t_ms in enumerate(times_seq, start=1):
            rows.append({
                "operation": "fft",
                "method": "numpy_seq",
                "N": n,
                "workers": 1,
                "run": run_idx,
                "time_ms": round(t_ms, 6),
                "error_relative": 0.0,
                "machine": machine,
                "python_version": py_ver,
            })

        # SciPy multi-worker
        for w in WORKERS_LIST:
            times_par, y_par = benchmark_one(lambda arr, workers=w: fft_parallel(arr, workers=workers), x)
            err = relative_error(y_ref, y_par)
            assert err < REL_TOL, f"Error terlalu besar untuk N={n}, workers={w}: {err}"
            for run_idx, t_ms in enumerate(times_par, start=1):
                rows.append({
                    "operation": "fft",
                    "method": "scipy_fft",
                    "N": n,
                    "workers": w,
                    "run": run_idx,
                    "time_ms": round(t_ms, 6),
                    "error_relative": float(f"{err:.6e}"),
                    "machine": machine,
                    "python_version": py_ver,
                })

    fieldnames = [
        "operation", "method", "N", "workers", "run",
        "time_ms", "error_relative", "machine", "python_version",
    ]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["N", "method", "workers"])["time_ms"]
        .agg(["median", "min", "max"])
        .reset_index()
    )
    print(f"CSV tersimpan: {OUT_CSV} ({len(rows)} baris)")
    print("\n=== Ringkasan Waktu (ms) ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
