# -*- coding: utf-8 -*-
"""
Demo Anggota 2 — Korelasi CPU (Numba)
Skrip ini khusus untuk demo kecil saat presentasi.
Hasil benchmark final ada di results/raw/correlation_cpu.csv.
"""
import os

# Kunci thread BLAS/OpenMP SEBELUM import numpy/numba
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import platform
from pathlib import Path
from time import perf_counter

import numba as nb
import numpy as np
import psutil

from src.correlation_cpu import correlation_parallel, correlation_sequential


def error_l2(ref, out):
    ref_c = ref.astype(np.complex128)
    out_c = out.astype(np.complex128)
    den = np.linalg.norm(ref_c)
    diff = np.linalg.norm(ref_c - out_c)
    return float(diff / den if den else diff)


# 1. Periksa Perangkat CPU
print("=== 1. INFORMASI PERANGKAT CPU ===")
print("Host          :", platform.node())
print("OS            :", platform.platform())
print("CPU           :", platform.processor())
print("Core fisik/log :", psutil.cpu_count(logical=False), "/", psutil.cpu_count(logical=True))
print("RAM (GiB)     :", round(psutil.virtual_memory().total / (1024**3), 2))
print("NumPy         :", np.__version__)
print("Numba         :", nb.__version__)
print("Numba Threads :", nb.config.NUMBA_NUM_THREADS)

# 2. Bandingkan dengan NumPy (Data Uji Kecil yang Sama dengan Anggota 3)
print("\n=== 2. UJI KEBENARAN (DATA KECIL) ===")
x = np.array([1 + 1j, 2 - 1j, -1 + 2j, 3 + 0j], dtype=np.complex64)
h = np.array([1 - 1j, 2 + 1j], dtype=np.complex64)

ref = np.correlate(x, h, mode="valid")
out_seq = correlation_sequential(x, h)
out_par = correlation_parallel(x, h)

err_seq = error_l2(ref, out_seq)
err_par = error_l2(ref, out_par)

print("Referensi NumPy   :", ref)
print("Korelasi Seq CPU  :", out_seq, "| Galat L2:", f"{err_seq:.3e}")
print("Korelasi Par CPU  :", out_par, "| Galat L2:", f"{err_par:.3e}")

assert err_seq < 1e-4, "Error sequential melebihi 1e-4!"
assert err_par < 1e-4, "Error parallel melebihi 1e-4!"
print("Status: Kedua uji lulus (< 1e-4)")

# 3. Contoh Waktu Operasi CPU (Setelah Warm-up JIT)
print("\n=== 3. CONTOH WAKTU OPERASI (DATA KECIL) ===")
def time_cpu(fn, threads=1):
    nb.set_num_threads(threads)
    fn()  # warm-up (memisahkan kompilasi JIT)
    t0 = perf_counter()
    fn()
    return (perf_counter() - t0) * 1000.0

print(f"Korelasi Seq (p=1) : {time_cpu(lambda: correlation_sequential(x, h), threads=1):.4f} ms")
print(f"Korelasi Par (p=4) : {time_cpu(lambda: correlation_parallel(x, h), threads=4):.4f} ms")

# 4. Ringkasan File Hasil Final
print("\n=== 4. HASIL FINAL ===")
csv_path = Path("results/raw/correlation_cpu.csv")
if csv_path.exists():
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    print(f"File ditemukan: {csv_path} ({len(lines) - 1} baris data)")
else:
    print(f"File {csv_path} belum ditemukan.")