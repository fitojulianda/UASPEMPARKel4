import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import numba as nb
from src.cpu import compute, parallel, serial

TOL = 1e-4


def rel_error(ref, test):
    ref_norm = float(np.linalg.norm(ref.astype(np.complex128)))
    diff_norm = float(np.linalg.norm(ref.astype(np.complex128) - test.astype(np.complex128)))
    return diff_norm / ref_norm if ref_norm > 0 else diff_norm


def _make_sample(n=10_000, seed=2026):
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
    h = x[:128].copy()
    return x, h


def test_fft_cpu():
    x, _ = _make_sample()
    ref = np.fft.fft(x.astype(np.complex128))
    for p in (1, 2, 4, 8):
        if p > nb.config.NUMBA_NUM_THREADS:
            continue
        out = compute(x, None, "par", p)
        assert out.shape == x.shape
        assert rel_error(ref, out) < TOL


def test_batch_fft_cpu():
    x, _ = _make_sample()
    xb = x.reshape(10, -1)
    ref = np.fft.fft(xb.astype(np.complex128))
    out = compute(xb, None, "par", 2)
    assert out.shape == xb.shape
    assert rel_error(ref, out) < TOL


def test_correlation_cpu():
    x, h = _make_sample()
    ref = np.correlate(x.astype(np.complex128), h.astype(np.complex128), mode="valid")

    out_seq = serial(x, h)
    assert len(out_seq) == len(x) - len(h) + 1
    assert rel_error(ref, out_seq) < TOL

    for p in (1, 2, 4, 8):
        if p > nb.config.NUMBA_NUM_THREADS:
            continue
        nb.set_num_threads(p)
        out_par = parallel(x, h)
        assert len(out_par) == len(x) - len(h) + 1
        assert rel_error(ref, out_par) < TOL