
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

CPU_FILE = PROJECT / "results/raw/cpu/correlation_cpu_final.csv"
GPU_FILE = (
    PROJECT / "results/raw/gpu/paket_anggota3_raw/gpu_final_corr.csv"
)
GPU_REPEAT_FILE = (
    PROJECT / "results/raw/gpu/paket_anggota3_raw/"
    "gpu_repeat_20261226_113232.csv"
)

OUT = PROJECT / "results/processed"
FIG = PROJECT / "results/figures"
PAPER = PROJECT / "paper"

for folder in [OUT, FIG, PAPER]:
    folder.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Baca data
    cpu = pd.read_csv(CPU_FILE)
    gpu = pd.read_csv(GPU_FILE)
    gpu_repeat = pd.read_csv(GPU_REPEAT_FILE)

    # 2. Ambil measured saja
    cpu = cpu[
        (cpu["phase"] == "measured") &
        (cpu["operation"] == "correlation")
    ].copy()

    gpu = gpu[
        (gpu["phase"] == "measured") &
        (gpu["operation"] == "correlation")
    ].copy()

    gpu_repeat = gpu_repeat[
        (gpu_repeat["phase"] == "measured") &
        (gpu_repeat["operation"] == "correlation")
    ].copy()

    # 3. Validasi dataset
    assert cpu["dataset"].eq(
        "final_npz_b_tpl1024_1152"
    ).all(), "Dataset CPU tidak sesuai."

    assert gpu["dataset"].eq(
        "final_npz"
    ).all(), "Dataset GPU tidak sesuai."

    # 4. Ringkasan CPU berdasarkan metode dan thread
    cpu_summary = (
        cpu.groupby(["N", "method", "threads"])
        .agg(
            runs=("time_ms", "count"),
            median_ms=("time_ms", "median"),
            mean_ms=("time_ms", "mean"),
            std_ms=("time_ms", "std"),
            error_max=("error_relative", "max"),
        )
        .reset_index()
    )

    assert (cpu_summary["runs"] == 5).all(), (
        "Jumlah pengulangan CPU tidak sesuai."
    )

    # 5. Baseline CPU sequential
    seq = (
        cpu_summary[cpu_summary["method"] == "seq_numba"]
        [["N", "median_ms", "error_max"]]
        .rename(columns={
            "median_ms": "cpu_seq_median_ms",
            "error_max": "cpu_seq_error_max"
        })
    )

    # 6. Konfigurasi CPU tercepat untuk setiap N
    best_cpu = (
        cpu_summary.sort_values("median_ms")
        .groupby("N")
        .first()
        .reset_index()
        [["N", "method", "threads", "median_ms"]]
        .rename(columns={
            "method": "best_cpu_method",
            "threads": "best_cpu_threads",
            "median_ms": "cpu_best_median_ms"
        })
    )

    # 7. Ringkasan GPU awal
    gpu_summary = (
        gpu.groupby("N")
        .agg(
            gpu_runs=("time_ms", "count"),
            gpu_median_ms=("time_ms", "median"),
            gpu_mean_ms=("time_ms", "mean"),
            gpu_std_ms=("time_ms", "std"),
            gpu_h2d_median_ms=("h2d_ms", "median"),
            gpu_kernel_median_ms=("kernel_ms", "median"),
            gpu_d2h_median_ms=("d2h_ms", "median"),
            gpu_error_max=("error_relative", "max"),
        )
        .reset_index()
    )

    assert (gpu_summary["gpu_runs"] == 5).all(), (
        "Jumlah pengukuran GPU awal tidak sesuai."
    )

    # 8. Ringkasan pengulangan GPU
    repeat_summary = (
        gpu_repeat.groupby("N")
        .agg(
            gpu_repeat_runs=("time_ms", "count"),
            gpu_repeat_median_ms=("time_ms", "median"),
        )
        .reset_index()
    )

    assert (repeat_summary["gpu_repeat_runs"] == 15).all(), (
        "Jumlah pengulangan GPU tidak sesuai."
    )

    # 9. Gabungkan hasil CPU dan GPU
    result = (
        seq.merge(best_cpu, on="N")
        .merge(gpu_summary, on="N")
        .merge(repeat_summary, on="N", how="left")
        .sort_values("N")
    )

    # Speedup > 1 berarti GPU lebih cepat
    result["gpu_speedup_vs_cpu_seq"] = (
        result["cpu_seq_median_ms"] /
        result["gpu_median_ms"]
    )

    result["gpu_speedup_vs_cpu_best"] = (
        result["cpu_best_median_ms"] /
        result["gpu_median_ms"]
    )

    result["gpu_transfer_median_ms"] = (
        result["gpu_h2d_median_ms"] +
        result["gpu_d2h_median_ms"]
    )

    result["gpu_transfer_share_percent"] = (
        result["gpu_transfer_median_ms"] /
        result["gpu_median_ms"] * 100
    )

    # 10. Simpan tabel
    csv_path = OUT / "correlation_cpu_gpu_comparison.csv"
    result.to_csv(csv_path, index=False)

    # 11. Grafik waktu eksekusi
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        result["N"], result["cpu_seq_median_ms"],
        marker="o", linewidth=2,
        label="CPU Sequential"
    )

    ax.plot(
        result["N"], result["cpu_best_median_ms"],
        marker="s", linewidth=2,
        label="CPU Best Configuration"
    )

    ax.plot(
        result["N"], result["gpu_median_ms"],
        marker="^", linewidth=2,
        label="GPU Tesla T4 (Total)"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Ukuran Data (N)")
    ax.set_ylabel("Median Waktu Eksekusi (ms)")
    ax.set_title("Perbandingan Korelasi CPU dan GPU")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        FIG / "correlation_cpu_gpu_execution.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # 12. Grafik speedup GPU terhadap CPU terbaik
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        result["N"],
        result["gpu_speedup_vs_cpu_best"],
        marker="o",
        linewidth=2,
        label="GPU vs Best CPU"
    )

    ax.axhline(
        1,
        linestyle="--",
        label="Break-even (Speedup = 1)"
    )

    ax.set_xscale("log")
    ax.set_xlabel("Ukuran Data (N)")
    ax.set_ylabel("Speedup GPU terhadap CPU")
    ax.set_title("Speedup Korelasi GPU terhadap CPU Terbaik")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        FIG / "correlation_gpu_speedup.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # 13. Tulis analisis Markdown
    lines = [
        "# Analisis Korelasi CPU vs GPU",
        "",
        "Dataset CPU: final_npz_b_tpl1024_1152.",
        "Dataset GPU: final_npz.",
        "Keduanya menggunakan array b dan template b[1024:1152].",
        "GPU menggunakan waktu total yang mencakup transfer dan operasi.",
        "",
        "## Hasil perbandingan",
        "",
        result.to_markdown(index=False),
        "",
        "## Interpretasi",
        "",
    ]

    for row in result.itertuples():
        if row.gpu_speedup_vs_cpu_best > 1:
            verdict = "GPU lebih cepat daripada konfigurasi CPU terbaik."
        elif row.gpu_speedup_vs_cpu_best < 1:
            verdict = "CPU terbaik lebih cepat daripada GPU."
        else:
            verdict = "Waktu GPU dan CPU terbaik hampir sama."

        lines.append(
            f"- N={row.N:,}: speedup GPU "
            f"{row.gpu_speedup_vs_cpu_best:.3f}x. {verdict}"
        )

    lines += [
        "",
        "Catatan: speedup dihitung menggunakan median waktu total.",
        "Data GPU awal dan pengulangan dilaporkan terpisah.",
        "Kesetaraan implementasi dan metode pengukuran perlu diperhatikan."
    ]

    md_path = PAPER / "correlation_cpu_gpu_analysis.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # 14. Cetak hasil
    print("\nPERBANDINGAN KORELASI CPU-GPU")
    print(result.to_string(index=False))

    faster = result[
        result["gpu_speedup_vs_cpu_best"] > 1
    ]

    if not faster.empty:
        print(
            "\nUkuran pertama GPU lebih cepat dari CPU terbaik:",
            f"N={int(faster.iloc[0]['N']):,}"
        )
    else:
        print("\nGPU belum lebih cepat dari CPU terbaik pada ukuran yang diuji.")

    print("\nFILE BERHASIL DIBUAT:")
    print(csv_path)
    print(FIG / "correlation_cpu_gpu_execution.png")
    print(FIG / "correlation_gpu_speedup.png")
    print(md_path)


if __name__ == "__main__":
    main()
