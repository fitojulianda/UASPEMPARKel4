
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Lokasi utama proyek
PROJECT = Path(__file__).resolve().parent.parent

# Lokasi data benchmark GPU
RAW = PROJECT / "results/raw/gpu/paket_anggota3_raw"

INITIAL_CSV = RAW / "gpu_final.csv"
REPEAT_CSV = RAW / "gpu_repeat_20261226_113232.csv"

# Folder output
PROCESSED = PROJECT / "results/processed"
FIGURES = PROJECT / "results/figures"

PROCESSED.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def load_summary(path, label):
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    df = pd.read_csv(path)

    required = {
        "operation", "N", "phase",
        "time_ms", "dataset"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom hilang: {missing}")

    measured = df[df["phase"] == "measured"].copy()

    if measured.empty:
        raise ValueError(f"Tidak ada measured runs: {path}")

    # Pastikan dataset yang digunakan adalah final_npz
    if not measured["dataset"].eq("final_npz").all():
        raise ValueError(
            f"Dataset tidak sesuai pada {path.name}"
        )

    summary = (
        measured
        .groupby(["operation", "N"])
        .agg(
            runs=("time_ms", "count"),
            median_ms=("time_ms", "median"),
            mean_ms=("time_ms", "mean"),
            std_ms=("time_ms", "std"),
            min_ms=("time_ms", "min"),
            max_ms=("time_ms", "max"),
        )
        .reset_index()
    )

    summary["cv_percent"] = (
        summary["std_ms"] / summary["mean_ms"] * 100
    )

    summary["source"] = label

    return summary


def main():

    print("MEMBACA BENCHMARK GPU...")

    initial = load_summary(INITIAL_CSV, "GPU awal")
    repeat = load_summary(REPEAT_CSV, "GPU pengulangan")

    # Validasi jumlah pengukuran
    if not (initial["runs"] == 5).all():
        raise ValueError(
            "Benchmark awal seharusnya memiliki 5 measured runs."
        )

    if not (repeat["runs"] == 15).all():
        raise ValueError(
            "Benchmark pengulangan seharusnya memiliki 15 measured runs."
        )

    # Gabungkan hanya operasi dan ukuran yang diuji di kedua sesi
    keys = ["operation", "N"]

    comparison = initial.merge(
        repeat,
        on=keys,
        how="inner",
        suffixes=("_initial", "_repeat")
    )

    if len(comparison) != 4:
        raise ValueError(
            f"Seharusnya ada 4 kombinasi yang sama, ditemukan {len(comparison)}."
        )

    comparison["median_change_percent"] = (
        (
            comparison["median_ms_repeat"]
            / comparison["median_ms_initial"]
        ) - 1
    ) * 100

    # Simpan tabel perbandingan
    csv_output = (
        PROCESSED / "gpu_initial_repeat_comparison.csv"
    )

    comparison.to_csv(csv_output, index=False)

    # Label sumbu X
    labels = [
        f"{row.operation.title()}\nN={row.N:,}".replace(",", ".")
        for row in comparison.itertuples()
    ]

    x = list(range(len(comparison)))
    width = 0.36

    # =====================================
    # GRAFIK 1: PERBANDINGAN MEDIAN WAKTU
    # =====================================

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        [i - width / 2 for i in x],
        comparison["median_ms_initial"],
        width,
        label="GPU Awal"
    )

    ax.bar(
        [i + width / 2 for i in x],
        comparison["median_ms_repeat"],
        width,
        label="GPU Pengulangan"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_xlabel("Operasi dan Ukuran Data")
    ax.set_ylabel("Median Waktu Eksekusi (ms)")
    ax.set_title(
        "Perbandingan Median Waktu Benchmark GPU"
    )

    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()

    median_output = (
        FIGURES / "gpu_initial_vs_repeat_median.png"
    )

    fig.savefig(
        median_output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # =====================================
    # GRAFIK 2: PERBANDINGAN CV
    # =====================================

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        [i - width / 2 for i in x],
        comparison["cv_percent_initial"],
        width,
        label="GPU Awal"
    )

    ax.bar(
        [i + width / 2 for i in x],
        comparison["cv_percent_repeat"],
        width,
        label="GPU Pengulangan"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_xlabel("Operasi dan Ukuran Data")
    ax.set_ylabel("Coefficient of Variation (%)")
    ax.set_title(
        "Perbandingan Kestabilan Benchmark GPU"
    )

    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()

    cv_output = (
        FIGURES / "gpu_initial_vs_repeat_cv.png"
    )

    fig.savefig(
        cv_output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # =====================================
    # TAMPILKAN HASIL
    # =====================================

    print("\nPERBANDINGAN GPU AWAL DAN PENGULANGAN")

    print(
        comparison[
            [
                "operation",
                "N",
                "runs_initial",
                "runs_repeat",
                "median_ms_initial",
                "median_ms_repeat",
                "cv_percent_initial",
                "cv_percent_repeat",
                "median_change_percent",
            ]
        ].to_string(index=False)
    )

    print("\nBERHASIL MEMBUAT 2 GRAFIK:")
    print(median_output)
    print(cv_output)
    print("\nTABEL:")
    print(csv_output)


if __name__ == "__main__":
    main()
