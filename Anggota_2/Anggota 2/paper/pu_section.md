import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import csv
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from scipy.fft import fft as scipy_fft

SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
THREADS = [1, 2, 4, 8]
REPEATS = 5
DATASET_NAME = "synthetic_seed2026"
OUT_CSV = Path("results/raw/fft_cpu.csv")


def rel_error(ref, test):
    ref64 = ref.astype(np.complex128)
    diff64 = ref64 - test.astype(np.complex128)
    return float(np.linalg.norm(diff64) / np.linalg.norm(ref64))


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    machine = f"{platform.node()} ({platform.processor()})"
    rng = np.random.default_rng(2026)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "operation", "method", "dataset", "N", "threads", "run", "phase",
            "time_ms", "h2d_ms", "kernel_ms", "d2h_ms", "error_relative",
            "machine", "peak_ram_mib", "peak_vram_mib",
        ])

        for n in SIZES:
            print(f"=== Mengukur FFT N = {n:,} ({DATASET_NAME}) ===")
            x = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
            ref = np.fft.fft(x.astype(np.complex128))

            jobs = [("numpy_fft", 1)] + [("scipy_fft", p) for p in THREADS]

            for method, p in jobs:
                for r in range(REPEATS + 2):
                    phase = "cold" if r == 0 else ("warmup" if r == 1 else "measured")
                    run_id = 0 if r < 2 else r - 1

                    t0 = perf_counter()
                    if method == "numpy_fft":
                        y = np.fft.fft(x).astype(np.complex64, copy=False)
                    else:
                        y = scipy_fft(x, workers=p).astype(np.complex64, copy=False)
                    dt_ms = (perf_counter() - t0) * 1000.0

                    err = rel_error(ref, y)
                    ram_mib = round(psutil.Process().memory_info().rss / (1024**2), 2)

                    w.writerow([
                        "fft", method, DATASET_NAME, n, p, run_id, phase,
                        round(dt_ms, 4), "", "", "", f"{err:.3e}",
                        machine, ram_mib, "",
                    ])

                print(f"  [{method} p={p}] run terakhir: {dt_ms:.2f} ms | err={err:.2e}")

    print(f"\nSelesai! tersimpan -> {OUT_CSV}")


if __name__ == "__main__":
    main()