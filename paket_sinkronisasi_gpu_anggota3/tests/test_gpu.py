import numpy as np
import pytest
cp = pytest.importorskip("cupy")
from src.gpu_cupy import fft_gpu, correlation_gpu
from bench.benchmark_gpu import relative_error


@pytest.fixture
def x():
    return np.array([1+1j, 2-1j, -1+2j, 3+0j], dtype=np.complex64)


def test_fft(x):
    assert relative_error(np.fft.fft(x), cp.asnumpy(fft_gpu(cp.asarray(x)))) < 1e-4


@pytest.mark.parametrize("m", [1, 2, 4])
def test_correlation(x, m):
    t = np.array([1-1j, 2+1j, -2j, 1], dtype=np.complex64)[:m].copy()
    ref = np.correlate(x, t, "valid")
    got = cp.asnumpy(correlation_gpu(cp.asarray(x), cp.asarray(t)))
    assert got.shape == (len(x)-m+1,)
    assert relative_error(ref, got) < 1e-4
    assert np.argmax(np.abs(got)) == np.argmax(np.abs(ref))


def test_invalid(x):
    for t in [np.empty(0, np.complex64), np.ones(5, np.complex64)]:
        with pytest.raises(ValueError):
            correlation_gpu(cp.asarray(x), cp.asarray(t))


def test_zero():
    x = np.zeros(4, np.complex64)
    t = np.ones(2, np.complex64)
    assert relative_error(np.correlate(x,t,"valid"),
        cp.asnumpy(correlation_gpu(cp.asarray(x),cp.asarray(t)))) == 0
