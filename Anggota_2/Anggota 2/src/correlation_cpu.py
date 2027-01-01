"""
src/correlation_cpu.py
======================
Project : RF Signal Processing Acceleration (Topik A)
Owner   : Anggota 2
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

RANDOM_SEED = 2026
SAMPLE_SIZES = (10**4, 10**5, 10**6, 10**7)
THREAD_COUNTS = (1, 2, 4, 8)
TEMPLATE_LENGTH = 128
DATA_TYPE = np.complex64
ERROR_TOLERANCE = 1e-4


def _validate_inputs(x: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validasi bentuk, dimensi, dan tipe data input sesuai kesepakatan tim."""
    x_arr = np.ascontiguousarray(x, dtype=DATA_TYPE)
    t_arr = np.ascontiguousarray(template, dtype=DATA_TYPE)

    if x_arr.ndim != 1 or t_arr.ndim != 1:
        raise ValueError("Input x dan template harus berupa array 1D.")
    n = x_arr.shape[0]
    m = t_arr.shape[0]
    if m == 0:
        raise ValueError("Panjang template (M) tidak boleh 0.")
    if m > n:
        raise ValueError(f"Panjang template (M={m}) tidak boleh lebih besar dari sinyal (N={n}).")

    return x_arr, t_arr


def generate_signal(
    n: int,
    m: int = TEMPLATE_LENGTH,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Membuat sinyal I/Q sintetis complex64 ber-seed untuk uji awal."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(DATA_TYPE)
    template = x[1024 : 1024 + m].copy() if n >= 1024 + m else (
        rng.standard_normal(m) + 1j * rng.standard_normal(m)
    ).astype(DATA_TYPE)
    return x, template


@njit(cache=True)
def _corr_seq_kernel(x: np.ndarray, template_conj: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = template_conj.shape[0]
    out_len = n - m + 1
    out = np.empty(out_len, dtype=np.complex64)

    for i in range(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(m):
            acc += x[i + j] * template_conj[j]
        out[i] = acc
    return out


@njit(parallel=True, cache=True)
def _corr_par_kernel(x: np.ndarray, template_conj: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = template_conj.shape[0]
    out_len = n - m + 1
    out = np.empty(out_len, dtype=np.complex64)

    for i in prange(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(m):
            acc += x[i + j] * template_conj[j]
        out[i] = acc
    return out


def correlation_sequential(x: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Korelasi valid kompleks sekuensial (1 thread)."""
    x_arr, t_arr = _validate_inputs(x, template)
    t_conj = np.ascontiguousarray(np.conj(t_arr), dtype=DATA_TYPE)
    return _corr_seq_kernel(x_arr, t_conj)


def correlation_parallel(x: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Korelasi valid kompleks paralel (Numba prange). Setel thread di luar fungsi."""
    x_arr, t_arr = _validate_inputs(x, template)
    t_conj = np.ascontiguousarray(np.conj(t_arr), dtype=DATA_TYPE)
    return _corr_par_kernel(x_arr, t_conj)


def relative_l2_error(ref: np.ndarray, test: np.ndarray) -> float:
    """Menghitung error relatif ternormalisasi ||ref - test||_2 / ||ref||_2."""
    ref_norm = float(np.linalg.norm(ref))
    diff_norm = float(np.linalg.norm(ref - test))
    if ref_norm == 0.0:
        return diff_norm
    return diff_norm / ref_norm


def validate_correlation(
    x: np.ndarray,
    template: np.ndarray,
    tol: float = ERROR_TOLERANCE,
) -> dict:
    """Validasi hasil sequential dan parallel terhadap np.correlate(mode='valid')."""
    x_arr, t_arr = _validate_inputs(x, template)
    ref = np.correlate(x_arr, t_arr, mode="valid").astype(DATA_TYPE)
    out_seq = correlation_sequential(x_arr, t_arr)
    out_par = correlation_parallel(x_arr, t_arr)

    err_seq = relative_l2_error(ref, out_seq)
    err_par = relative_l2_error(ref, out_par)
    peak_ref = int(np.argmax(np.abs(ref)))
    peak_seq = int(np.argmax(np.abs(out_seq)))
    peak_par = int(np.argmax(np.abs(out_par)))

    passed = (
        err_seq < tol
        and err_par < tol
        and out_seq.shape == ref.shape
        and out_par.shape == ref.shape
        and peak_ref == peak_seq == peak_par
    )

    return {
        "passed": passed,
        "output_shape": ref.shape,
        "err_seq": err_seq,
        "err_par": err_par,
        "peak_ref": peak_ref,
        "peak_seq": peak_seq,
        "peak_par": peak_par,
    }


if __name__ == "__main__":
    x_small = np.array([1 + 1j, 2 - 1j, -1 + 2j, 3 + 0j], dtype=DATA_TYPE)
    t_small = np.array([1 - 1j, 2 + 1j], dtype=DATA_TYPE)
    print("Uji kecil:", validate_correlation(x_small, t_small))

    x_10k, t_128 = generate_signal(10**4)
    print("Uji 10^4 :", validate_correlation(x_10k, t_128))