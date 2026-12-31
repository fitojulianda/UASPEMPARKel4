"""Run from project root: python -m bench.benchmark_gpu --stream PATH"""
import argparse
import csv
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
import cupy as cp
from src.gpu_cupy import fft_gpu, correlation_gpu

FIELDS = "operation,method,dataset,N,threads,run,phase,time_ms,h2d_ms,kernel_ms,d2h_ms,error_relative,machine,peak_ram_mib,peak_vram_mib".split(",")


def relative_error(ref, actual):
    a = np.asarray(ref, dtype=np.complex128)
    b = np.asarray(actual, dtype=np.complex128)
    if a.shape != b.shape:
        raise ValueError("Shape mismatch")
    denom = np.linalg.norm(a)
    diff = np.linalg.norm(a-b)
    return float(diff / denom if denom else diff)


def check_small():
    x = np.array([1+1j, 2-1j, -1+2j, 3+0j], dtype=np.complex64)
    t = np.array([1-1j, 2+1j], dtype=np.complex64)
    for op, ref in [(lambda a,b: fft_gpu(a), np.fft.fft(x)),
                    (correlation_gpu, np.correlate(x,t,"valid"))]:
        result = cp.asnumpy(op(cp.asarray(x), cp.asarray(t)))
        err = relative_error(ref, result)
        if not err < 1e-4:
            raise AssertionError(f"Small test error {err}")


def measure(operation, x, template):
    # Events on the current CUDA stream. Host total includes allocations and copies.
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    start = time.perf_counter()
    events = [cp.cuda.Event() for _ in range(4)]
    events[0].record()
    gx = cp.asarray(x)
    gt = cp.asarray(template) if operation == "correlation" else None
    events[1].record()
    gy = fft_gpu(gx) if operation == "fft" else correlation_gpu(gx, gt)
    events[2].record()
    y = cp.asnumpy(gy)
    events[3].record()
    stream.synchronize()
    total = (time.perf_counter() - start) * 1000
    times = [cp.cuda.get_elapsed_time(events[i], events[i+1]) for i in range(3)]
    return y, total, times


def environment(path):
    dev = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = dev["name"].decode() if isinstance(dev["name"], bytes) else str(dev["name"])
    try:
        smi = subprocess.check_output(["nvidia-smi"], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        smi = str(exc)
    text = (f"GPU: {name}\nVRAM bytes: {dev['totalGlobalMem']}\n"
            f"OS: {platform.platform()}\nPython: {platform.python_version()}\n"
            f"NumPy: {np.__version__}\nCuPy: {cp.__version__}\n"
            f"CUDA runtime: {cp.cuda.runtime.runtimeGetVersion()}\n"
            f"CUDA driver: {cp.cuda.runtime.driverGetVersion()}\n{smi}")
    path.write_text(text, encoding="utf-8")
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", required=True, help="Verified iq_stream_10M_complex64.npy")
    parser.add_argument("--out", default="results/raw/gpu.csv")
    parser.add_argument("--dataset", default="iq_stream")
    args = parser.parse_args()
    data = np.load(args.stream, mmap_mode="r", allow_pickle=False)
    if data.ndim != 1 or data.dtype != np.complex64 or len(data) < 10_000_000:
        raise ValueError("Expected 1D complex64 stream with at least 10,000,000 samples")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    machine = environment(out.parent.parent / "gpu_environment.txt")
    check_small()
    template = np.ascontiguousarray(data[1024:1152])
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for n in (10_000, 100_000, 1_000_000, 10_000_000):
            if n > len(data):
                raise ValueError(f"Stream too short for N={n}")
            x = np.ascontiguousarray(data[:n])
            for operation in ("fft", "correlation"):
                ref = np.fft.fft(x) if operation == "fft" else np.correlate(x, template, "valid")
                for phase, run in [("cold", 0), ("warmup", 0)] + [("measured", i) for i in range(1,6)]:
                    y, total, (h2d, kernel, d2h) = measure(operation, x, template)
                    err = relative_error(ref, y)
                    if not err < 1e-4:
                        raise AssertionError(f"{operation} N={n}: error {err}")
                    writer.writerow(dict(operation=operation, method="cupy", dataset=args.dataset,
                        N=n, threads="", run=run, phase=phase, time_ms=total,
                        h2d_ms=h2d, kernel_ms=kernel, d2h_ms=d2h,
                        error_relative=err, machine=machine, peak_ram_mib="", peak_vram_mib=""))
                    f.flush()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

