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
import hashlib
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from scipy.fft import fft as scipy_fft

SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
THREADS = [1, 2, 4, 8]
REPEATS = 5

DATA_PATH = Path("data/final.npz")
DATASET_TAG = "final_npz_a_fft"
OUT_CSV = Path("results/raw/fft_cpu_final_npz.csv")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_error(ref: np.ndarray, test: np.ndarray) -> float:
    ref64 = ref.astype(np.complex128, copy=False)
    diff64 = ref64 - test.astype(np.complex128, copy=False)
    denom = float(np.linalg.norm(ref64))
    num = float(np.linalg.norm(diff64))
    return num / denom if denom > 0 else num


def main() -> None:
    if not DATA_PATH.exists() or not DATA_PATH.is_file():
        raise FileNotFoundError(f"File tidak ditemukan atau bukan file: {DATA_PATH}")

    if OUT_CSV.exists():
        raise FileExistsError(
            f"Target CSV sudah ada ({OUT_CSV}). Arsipkan/ganti nama dulu agar tidak menimpa hasil lama."
        )

    data_hash = sha256_file(DATA_PATH)
    with np.load(DATA_PATH, allow_pickle=False) as z:
        if "a" not in z.files:
            raise KeyError("Array 'a' tidak ditemukan di dalam data/final.npz.")
        a_full = np.ascontiguousarray(z["a"], dtype=np.complex64)

    max_n = max(SIZES)
    if a_full.ndim != 1 or a_full.shape[0] < max_n:
        raise ValueError(f"Panjang array 'a' tidak mencukupi: {a_full.shape}, butuh minimal {max_n}.")
    if not np.isfinite(a_full).all():
        raise ValueError("Array 'a' pada data/final.npz mengandung NaN atau Inf.")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    machine = f"{platform.node()} ({platform.processor() or platform.machine()})"
    dataset_label = f"{DATASET_TAG}:sha256={data_hash[:12]}"

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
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
        ])

        for n in SIZES:
            print(f"=== Mengukur FFT N = {n:,} ({DATASET_TAG}) ===")
            x = a_full[:n]
            ref = np.fft.fft(x.astype(np.complex128))

            jobs = [("numpy_fft", 1)] + [("scipy_fft", p) for p in THREADS]

            for method, p in jobs:
                dt_ms = 0.0
                err = 0.0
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
                        "fft",
                        method,
                        dataset_label,
                        n,
                        p,
                        run_id,
                        phase,
                        round(dt_ms, 4),
                        "",
                        "",
                        "",
                        f"{err:.3e}",
                        machine,
                        ram_mib,
                        "",
                    ])

                print(f"  [{method} p={p}] run terakhir: {dt_ms:.2f} ms | err={err:.2e}")

    print(f"\nSelesai! Hasil tersimpan terpisah di -> {OUT_CSV}")


if __name__ == "__main__":
    main()