import numpy as np
import pytest

from src.config import DTYPE, REL_TOL, SAMPLE_SIZES, WORKERS_LIST, generate_synthetic_signal
from src.fft_cpu import fft_parallel, fft_sequential, relative_error


def test_fft_small_complex():
    x = np.array([1 + 1j, 2 - 1j, -1 + 2j, 3 + 0j], dtype=DTYPE)
    y_ref = fft_sequential(x)
    y_par = fft_parallel(x, workers=2)

    assert y_ref.shape == x.shape
    assert y_par.shape == x.shape
    assert y_par.dtype == DTYPE
    assert relative_error(y_ref, y_par) < REL_TOL


def test_fft_zero_signal():
    x = np.zeros(128, dtype=DTYPE)
    y_ref = fft_sequential(x)
    y_par = fft_parallel(x, workers=4)

    assert relative_error(y_ref, y_par) == 0.0


@pytest.mark.parametrize("n", SAMPLE_SIZES[:3])  # 10^4, 10^5, 10^6 agar pytest cepat
@pytest.mark.parametrize("workers", WORKERS_LIST)
def test_fft_sizes_and_workers(n, workers):
    x = generate_synthetic_signal(n)
    y_ref = fft_sequential(x)
    y_par = fft_parallel(x, workers=workers)

    assert y_par.shape == (n,)
    assert y_par.dtype == DTYPE
    assert relative_error(y_ref, y_par) < REL_TOL
