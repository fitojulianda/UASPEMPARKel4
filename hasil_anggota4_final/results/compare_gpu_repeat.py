import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OLD = Path("results/raw/gpu/gpu.csv")
NEW = Path("results/raw/gpu/gpu_repeat_20261226_113232.csv")
OUT = Path("results/processed")
FIG = Path("results/figures")

OUT.mkdir(exist_ok=True, parents=True)
FIG.mkdir(exist_ok=True, parents=True)

def summarize(path, label):
    df = pd.read_csv(path)

    required = {
        "operation", "method", "dataset", "N",
        "phase", "time_ms", "h2d_ms",
        "kernel_ms", "d2h_ms", "error_relative"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom hilang: {missing}")

    df = df[df["phase"] == "measured"].copy()

    result = (
        df.groupby(["operation", "method", "dataset", "N"])
        .agg(
            runs=("time_ms", "count"),
            median_ms=("time_ms", "median"),
            mean_ms=("time_ms", "mean"),
            std_ms=("time_ms", "std"),
            min_ms=("time_ms", "min"),
            max_ms=("time_ms", "max"),
            h2d_median_ms=("h2d_ms", "median"),
            kernel_median_ms=("kernel_ms", "median"),
            d2h_median_ms=("d2h_ms", "median"),
            error_max=("error_relative", "max"),
        )
        .reset_index()
    )

    result["cv_percent"] = (
        result["std_ms"] / result["mean_ms"] * 100
    )
    result["source"] = label
    return result


old = summarize(OLD, "GPU_awal")
new = summarize(NEW, "GPU_ulang")

# Gabungkan hanya kombinasi yang tersedia di kedua data.
keys = ["operation", "method", "dataset", "N"]

comparison = old.merge(
    new,
    on=keys,
    how="inner",
    suffixes=("_old", "_repeat")
)

if comparison.empty:
    raise ValueError("Tidak ditemukan kombinasi yang sama.")

comparison["median_change_percent"] = (
    (comparison["median_ms_repeat"] /
     comparison["median_ms_old"] - 1) * 100
)

comparison.to_csv(
    OUT / "gpu_repeat_comparison.csv",
    index=False
)

print("\nPERBANDINGAN GPU LAMA DAN ULANGAN")
print(comparison[
    keys + [
        "runs_old", "runs_repeat",
        "median_ms_old", "median_ms_repeat",
        "cv_percent_old", "cv_percent_repeat",
        "median_change_percent"
    ]
].to_string(index=False))

# Grafik perbandingan median waktu.
labels = [
    f"{row.operation}\nN={row.N:,}"
    for row in comparison.itertuples()
]

x = range(len(comparison))
width = 0.35

plt.figure(figsize=(11, 6))
plt.bar(
    [i - width/2 for i in x],
    comparison["median_ms_old"],
    width,
    label="GPU awal"
)
plt.bar(
    [i + width/2 for i in x],
    comparison["median_ms_repeat"],
    width,
    label="GPU ulang"
)
plt.xticks(list(x), labels)
plt.ylabel("Median waktu (ms)")
plt.title("Perbandingan Median Benchmark GPU")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "gpu_repeat_median_comparison.png", dpi=200)
plt.close()

# Grafik perbandingan kestabilan.
plt.figure(figsize=(11, 6))
plt.bar(
    [i - width/2 for i in x],
    comparison["cv_percent_old"],
    width,
    label="GPU awal"
)
plt.bar(
    [i + width/2 for i in x],
    comparison["cv_percent_repeat"],
    width,
    label="GPU ulang"
)
plt.xticks(list(x), labels)
plt.ylabel("Coefficient of Variation (%)")
plt.title("Perbandingan Variasi Waktu Benchmark GPU")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "gpu_repeat_cv_comparison.png", dpi=200)
plt.close()

print("\nAnalisis selesai.")
print("CSV: results/processed/gpu_repeat_comparison.csv")
print("Grafik: results/figures/")