"""Separate RadioML frame check. Only load the lecturer's trusted verified pickle."""
import argparse
import hashlib
from pathlib import Path
import pickle
import numpy as np
import cupy as cp
from src.gpu_cupy import fft_gpu, correlation_gpu
from bench.benchmark_gpu import relative_error


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--sha256", required=True, help="Expected SHA-256 from lecturer")
    a = p.parse_args()
    path = Path(a.file)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    if h.hexdigest().lower() != a.sha256.lower():
        raise ValueError("SHA-256 mismatch; pickle not opened")
    with path.open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    key = sorted(data)[0]
    frame = np.asarray(data[key][0])
    if frame.ndim != 2 or frame.shape[0] != 2 or frame.shape[1] < 64:
        raise ValueError(f"Unexpected frame shape {frame.shape}")
    x = np.ascontiguousarray(frame[0] + 1j*frame[1], dtype=np.complex64)
    t = x[32:64].copy()
    print("key:", key, "frame index: 0")
    for name, ref, got in [
        ("fft", np.fft.fft(x), cp.asnumpy(fft_gpu(cp.asarray(x)))),
        ("correlation", np.correlate(x,t,"valid"),
         cp.asnumpy(correlation_gpu(cp.asarray(x),cp.asarray(t))))]:
        err = relative_error(ref, got)
        print(name, "relative error:", err)
        if not err < 1e-4:
            raise AssertionError(name)
        if name == "correlation":
            print("peak reference/GPU:", np.argmax(abs(ref)), np.argmax(abs(got)))


if __name__ == "__main__":
    main()
