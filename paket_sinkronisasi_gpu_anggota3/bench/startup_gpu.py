"""Separate startup diagnostics; timings are not included in measured CSV."""
import time
import cupy as cp
from cupyx.scipy.fft import get_fft_plan
from src.gpu_cupy import _CORRELATION


def timed(label, fn):
    cp.cuda.runtime.deviceSynchronize()
    start = time.perf_counter()
    result = fn()
    cp.cuda.runtime.deviceSynchronize()
    print(label, "ms:", (time.perf_counter()-start)*1000)
    return result


def main():
    start = time.perf_counter()
    cp.cuda.runtime.free(0)
    cp.cuda.runtime.deviceSynchronize()
    print("CUDA context initialization ms:", (time.perf_counter()-start)*1000)
    timed("RawKernel compile or cache load", _CORRELATION.compile)
    for n in (10_000, 100_000, 1_000_000, 10_000_000):
        x = cp.empty(n, dtype=cp.complex64)
        plan = timed(f"Explicit FFT plan creation N={n}", lambda: get_fft_plan(x, axes=(-1,), value_type="C2C"))
        del plan, x


if __name__ == "__main__":
    main()
