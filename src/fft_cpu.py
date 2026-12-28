import numpy as np
from scipy import fft


def fft_sequential(x: np.ndarray) -> np.ndarray:
    """FFT CPU sekuensial menggunakan NumPy."""
    x = np.asarray(x, dtype=np.complex64)
    return np.fft.fft(x)


def fft_parallel(x: np.ndarray, workers: int = 1) -> np.ndarray:
    """FFT CPU multi-worker menggunakan SciPy."""
    x = np.asarray(x, dtype=np.complex64)
    return fft.fft(x, workers=workers)


def relative_error(reference: np.ndarray, result: np.ndarray) -> float:
    """Menghitung galat relatif L2: ||result - reference|| / ||reference||."""
    ref = np.asarray(reference)
    got = np.asarray(result)
    denom = np.linalg.norm(ref)
    if denom == 0:
        return float(np.linalg.norm(got - ref))
    return float(np.linalg.norm(got - ref) / denom)
