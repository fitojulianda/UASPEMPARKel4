import os

# 1. Kunci thread pustaka numerik SEBELUM import numpy/numba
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

import numba as nb
import numpy as np
import psutil

from src.correlation_cpu import (
    correlation_parallel,
    correlation_sequential,
)
def rel_error(ref, test):
    ref_norm = float(np.linalg.norm(ref.astype(np.complex128)))
    diff_norm = float(
        np.linalg.norm(ref.astype(np.complex128) - test.astype(np.complex128))
    )
    return diff_norm / ref_norm if ref_norm > 0 else diff_norm

# 2. Konfigurasi eksperimen resmi
DATA_PATH = Path("data/final.npz")
OUT_CSV = Path("results/raw/correlation_cpu.csv")
DATASET_TAG = "final_npz_b_tpl1024_1152"

SIZES = (10_000, 100_000, 1_000_000, 10_000_000)
THREADS = (1, 2, 4, 8)
REPEATS = 5
TOL = 1e-4


def load_signal_and_template(path: Path):
    if not path.exists() or path.is_dir():
        raise FileNotFoundError(
            f"File dataset tidak valid atau tidak ditemukan: {path}"
        )

    z = np.load(path, allow_pickle=False)
    b = z["b"].astype(np.complex64, copy=False)
    template = b[1024:1152].copy()

    if template.size != 128:
        raise ValueError(f"Panjang template harus 128, dapat {template.size}")
    return b, template


def main():
    b, template = load_signal_and_template(DATA_PATH)
    host = f"{platform.node()} ({platform.processor()})"
    max_threads = nb.config.NUMBA_NUM_THREADS
    proc = psutil.Process()

    print(f"Machine       : {host}")
    print(f"Max Numba thr : {max_threads}")
    print(f"Dataset       : {DATASET_TAG} ({DATA_PATH})")
    print(f"Output CSV    : {OUT_CSV}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "operation",
        "method",
        "dataset",
        "N",
        "threads",
        "run",
        "phase",
        "time_ms",
        "h2d_ms",
        "kernel_ms",
        "d2h_ms",
        "error_relative",
        "machine",
        "peak_ram_mib",
        "peak_vram_mib",
    ]

    total_rows = 0
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for n in SIZES:
            if n > b.size:
                raise ValueError(f"Ukuran N={n} melebihi panjang sinyal b={b.size}")

            x = b[:n]
            print(f"\n=== Mengukur N = {n:,} ({DATASET_TAG}) ===")

            # Referensi presisi tinggi (di luar pengukuran waktu)
            ref = np.correlate(
                x.astype(np.complex128),
                template.astype(np.complex128),
                mode="valid",
            )

            jobs = [("seq_numba", 1)] + [
                ("numba_prange", p) for p in THREADS if p <= max_threads
            ]

            for method, p in jobs:
                # 1 cold + 1 warmup + 5 measured
                for r in range(REPEATS + 2):
                    if r == 0:
                        phase = "cold"
                        run_id = 0
                    elif r == 1:
                        phase = "warmup"
                        run_id = 0
                    else:
                        phase = "measured"
                        run_id = r - 1

                    nb.set_num_threads(p)
                    t0 = perf_counter()
                    if method == "seq_numba":
                        y = correlation_sequential(x, template)
                    else:
                        y = correlation_parallel(x, template)
                    dt_ms = (perf_counter() - t0) * 1000.0

                    err = float(rel_error(ref, y))
                    ram_mib = round(proc.memory_info().rss / (1024 ** 2), 2)

                    writer.writerow([
                        "correlation",
                        method,
                        DATASET_TAG,
                        n,
                        p,
                        run_id,
                        phase,
                        round(dt_ms, 5),
                        "",
                        "",
                        "",
                        f"{err:.6e}",
                        host,
                        ram_mib,
                        "",
                    ])
                    total_rows += 1

                    if not (err < TOL):
                        raise ArithmeticError(
                            f"Error melebihi batas TOR ({TOL}): "
                            f"N={n}, method={method}, p={p}, err={err}"
                        )

                f.flush()
                print(
                    f"  [{method:12s} p={p}] run terakhir: "
                    f"{dt_ms:8.2f} ms | err={err:.2e}"
                )

    print(f"\nSelesai! Total baris ditulis: {total_rows} -> {OUT_CSV}")


if __name__ == "__main__":
    main()