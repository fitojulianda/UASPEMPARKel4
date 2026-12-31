from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CSV_PATH = Path("results/raw/fft_cpu.csv")
OUT_PATH = Path("results/fft_cpu_loglog.png")


def main():
    df = pd.read_csv(CSV_PATH)
    summary = (
        df.groupby(["method", "workers", "N"], as_index=False)["time_ms"]
        .median()
        .sort_values("N")
    )

    plt.figure(figsize=(8, 5))

    # Baseline NumPy
    seq = summary[summary["method"] == "numpy_seq"]
    plt.loglog(seq["N"], seq["time_ms"], marker="o", linewidth=2, label="NumPy (sekuensial)")

    # SciPy multi-worker
    for w in sorted(summary[summary["method"] == "scipy_fft"]["workers"].unique()):
        sub = summary[(summary["method"] == "scipy_fft") & (summary["workers"] == w)]
        plt.loglog(sub["N"], sub["time_ms"], marker="s", linestyle="--", label=f"SciPy (workers={w})")

    plt.title("Waktu Eksekusi FFT CPU terhadap Ukuran Input (Skala Log-Log)")
    plt.xlabel("Ukuran Input (N sampel)")
    plt.ylabel("Median Waktu Eksekusi (ms)")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=200)
    print(f"Grafik tersimpan: {OUT_PATH}")


if __name__ == "__main__":
    main()
