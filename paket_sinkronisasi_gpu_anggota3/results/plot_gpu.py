"""Plot medians of measured GPU stages from the benchmark CSV."""
import argparse
import csv
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/raw/gpu.csv")
    p.add_argument("--out", default="results/figures")
    a = p.parse_args()
    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "measured"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for op in ("fft", "correlation"):
        subset = [r for r in rows if r["operation"] == op]
        sizes = sorted({int(r["N"]) for r in subset})
        if not sizes:
            raise ValueError(f"No measured rows for {op}")
        fig, ax = plt.subplots()
        for field in ("time_ms", "h2d_ms", "kernel_ms", "d2h_ms"):
            values = [median(float(r[field]) for r in subset if int(r["N"]) == n) for n in sizes]
            ax.plot(sizes, values, marker="o", label=field)
        ax.set(xscale="log", yscale="log", xlabel="N (samples)", ylabel="Median time (ms)", title=op)
        ax.grid(True, which="both", alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"gpu_{op}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
