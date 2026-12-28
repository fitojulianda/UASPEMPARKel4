import numpy as np

# Parameter eksperimen bersama (Topik A - Sinyal RF)
SEED = 2026
DTYPE = np.complex64
SAMPLE_SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
WORKERS_LIST = [1, 2, 4, 8]
REL_TOL = 1e-4

# Konfigurasi benchmark
WARMUP_RUNS = 1
MEASURED_RUNS = 5


def generate_synthetic_signal(n: int, seed: int = SEED, dtype=DTYPE) -> np.ndarray:
    """Generator sinyal I/Q sintetis yang reproducible untuk uji cepat."""
    rng = np.random.default_rng(seed)
    real = rng.standard_normal(n, dtype=np.float32)
    imag = rng.standard_normal(n, dtype=np.float32)
    return (real + 1j * imag).astype(dtype, copy=False)
