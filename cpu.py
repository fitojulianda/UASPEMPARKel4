"""
src/cpu.py
==========
Owner : Anggota 2 (CPU Parallel Computing)
Project : RF Signal Processing Acceleration (Topik A)
"""

import numpy as np
import numba as nb
from scipy.fft import fft


@nb.njit(inline="always", cache=True)
def dot_at(x, h_conj, i):
    """Menghitung satu titik korelasi kompleks valid."""
    acc = np.complex64(0.0 + 0.0j)
    for j in range(h_conj.size):
        acc += x[i + j] * h_conj[j]
    return acc


@nb.njit(cache=True)
def _serial_kernel(x, h_conj):
    size = x.size - h_conj.size + 1
    y = np.empty(size, dtype=np.complex64)
    for i in range(size):
        y[i] = dot_at(x, h_conj, i)
    return y


@nb.njit(parallel=True, cache=True)
def _parallel_kernel(x, h_conj):
    size = x.size - h_conj.size + 1
    y = np.empty(size, dtype=np.complex64)
    for i in nb.prange(size):
        y[i] = dot_at(x, h_conj, i)
    return y


def serial(x, h):
    """Korelasi kompleks sekuensial (1 thread)."""
    x_arr = np.ascontiguousarray(x, dtype=np.complex64)
    h_conj = np.ascontiguousarray(np.conj(h), dtype=np.complex64)
    return _serial_kernel(x_arr, h_conj)


def parallel(x, h):
    """Korelasi kompleks paralel (Numba prange). Setel thread di luar fungsi."""
    x_arr = np.ascontiguousarray(x, dtype=np.complex64)
    h_conj = np.ascontiguousarray(np.conj(h), dtype=np.complex64)
    return _parallel_kernel(x_arr, h_conj)


def compute(x, h, method, p=1):
    """
    Antarmuka terpadu untuk Anggota 1, 2, dan 4.
    - Jika h is None  -> operasi FFT (method: 'numpy' atau 'par')
    - Jika h not None -> operasi korelasi (method: 'numpy', 'loop', atau 'par')
    """
    if h is None:
        if method == "numpy":
            return np.fft.fft(x).astype(np.complex64, copy=False)
        return fft(x, workers=p).astype(np.complex64, copy=False)

    if method == "numpy":
        return np.correlate(x, h, mode="valid").astype(np.complex64, copy=False)
    if method == "loop":
        return serial(x, h)
    return parallel(x, h)