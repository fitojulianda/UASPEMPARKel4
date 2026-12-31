import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Lokasi proyek
PROJECT = Path(__file__).resolve().parent.parent

# Menggunakan data benchmark GPU awal
CSV_PATH = (
    PROJECT
    / "results/raw/gpu/paket_anggota3_raw/gpu_final.csv"
)

# Lokasi penyimpanan grafik
FIGURE_DIR = PROJECT / "results/figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = FIGURE_DIR / "gpu_initial_execution_median.png"


def main():
    # Memastikan file tersedia
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV GPU tidak ditemukan: {CSV_PATH}"
        )

    df = pd.read_csv(CSV_PATH)

    # Memeriksa kolom wajib
    required = {
        "operation",
        "dataset",
        "N",
        "phase",
        "time_ms",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Kolom CSV tidak ditemukan: {missing}"
        )

    # Hanya menggunakan pengukuran utama
    measured = df[df["phase"] == "measured"].copy()

    if measured.empty:
        raise ValueError("Data measured tidak ditemukan.")

    # Memastikan dataset yang dianalisis adalah final_npz
    datasets = measured["dataset"].unique()

    if list(datasets) != ["final_npz"]:
        raise ValueError(
            f"Dataset tidak sesuai: {datasets}"
        )

    # Menghitung median waktu setiap operasi dan ukuran data
    summary = (
        measured
        .groupby(["operation", "N"])
        .agg(
            runs=("time_ms", "count"),
            median_ms=("time_ms", "median"),
        )
        .reset_index()
    )

    # Memastikan setiap kombinasi mempunyai 5 pengukuran
    if not (summary["runs"] == 5).all():
        raise ValueError(
            "Jumlah pengukuran awal harus 5 per kombinasi."
        )

    # Membuat grafik
    fig, ax = plt.subplots(figsize=(9, 6))

    for operation in ["fft", "correlation"]:
        data = (
            summary[summary["operation"] == operation]
            .sort_values("N")
        )

        if len(data) != 4:
            raise ValueError(
                f"Jumlah ukuran data {operation} tidak lengkap."
            )

        label = (
            "FFT GPU"
            if operation == "fft"
            else "Correlation GPU"
        )

        ax.plot(
            data["N"],
            data["median_ms"],
            marker="o",
            linewidth=2,
            markersize=7,
            label=label,
        )

        # Menampilkan angka median pada grafik
        for x, y in zip(data["N"], data["median_ms"]):
            ax.annotate(
                f"{y:.3f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8,
            )

    # Format grafik
    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Ukuran Data (N)", fontsize=11)
    ax.set_ylabel("Median Waktu Eksekusi (ms)", fontsize=11)

    ax.set_title(
        "GPU Execution Time: FFT vs Correlation",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xticks([10_000, 100_000, 1_000_000, 10_000_000])
    ax.set_xticklabels(
        ["10⁴", "10⁵", "10⁶", "10⁷"]
    )

    ax.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.35,
    )

    ax.legend()
    fig.tight_layout()

    # Menyimpan grafik resolusi tinggi
    fig.savefig(
        OUTPUT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("GRAFIK GPU BERHASIL DIBUAT")
    print("\nRINGKASAN MEDIAN:")
    print(summary.to_string(index=False))
    print(f"\nFile gambar: {OUTPUT}")


if __name__ == "__main__":
    main()