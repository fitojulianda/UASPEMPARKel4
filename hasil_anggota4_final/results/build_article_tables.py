
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# 1. KONFIGURASI
# ==========================================================

PROJECT = Path(__file__).resolve().parent.parent

CPU_FFT = PROJECT / "results/raw/cpu/fft_cpu_final_npz.csv"
CPU_CORR = PROJECT / "results/raw/cpu/correlation_cpu_final.csv"

GPU_DIR = PROJECT / "results/raw/gpu/paket_anggota3_raw"

GPU_FFT = GPU_DIR / "gpu_final_fft.csv"
GPU_CORR = GPU_DIR / "gpu_final_corr.csv"

GPU_REPEAT = GPU_DIR / "gpu_repeat_20261226_113232.csv"

PROCESSED = PROJECT / "results/processed"
FIGURES = PROJECT / "results/figures"
PAPER = PROJECT / "paper"

TOLERANCE = 1e-4

for folder in [PROCESSED, FIGURES, PAPER]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. FUNGSI UMUM
# ==========================================================

def read_measured(path, operation, expected_dataset=None):
    """Membaca dan memvalidasi data measured."""

    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "operation",
        "method",
        "dataset",
        "N",
        "phase",
        "time_ms",
        "error_relative",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Kolom hilang pada {path.name}: {missing}"
        )

    df["N"] = pd.to_numeric(df["N"], errors="raise")
    df["time_ms"] = pd.to_numeric(
        df["time_ms"], errors="coerce"
    )
    df["error_relative"] = pd.to_numeric(
        df["error_relative"], errors="coerce"
    )

    df = df[
        (df["phase"] == "measured") &
        (df["operation"] == operation)
    ].copy()

    if df.empty:
        raise ValueError(
            f"Tidak ditemukan measured {operation}: {path.name}"
        )

    if df["time_ms"].isna().any() or (df["time_ms"] <= 0).any():
        raise ValueError(
            f"Waktu pengukuran tidak valid: {path.name}"
        )

    if (
        df["error_relative"].isna().any()
        or not (df["error_relative"] < TOLERANCE).all()
    ):
        raise ValueError(
            f"Error numerik melampaui toleransi: {path.name}"
        )

    if expected_dataset is not None:
        labels = df["dataset"].astype(str)

        if not labels.str.startswith(expected_dataset).all():
            raise ValueError(
                f"Label dataset tidak sesuai di {path.name}: "
                f"{labels.unique().tolist()}"
            )

    return df


def summarize(df, groups):
    """Menghitung statistik waktu pengukuran."""

    return (
        df.groupby(groups, dropna=False)
        .agg(
            runs=("time_ms", "count"),
            median_ms=("time_ms", "median"),
            mean_ms=("time_ms", "mean"),
            std_ms=("time_ms", "std"),
            min_ms=("time_ms", "min"),
            max_ms=("time_ms", "max"),
            error_max=("error_relative", "max"),
        )
        .reset_index()
    )


def best_cpu_configuration(df):
    """Memilih konfigurasi CPU tercepat berdasarkan median."""

    summary = summarize(
        df,
        ["N", "method", "threads", "dataset"]
    )

    if not (summary["runs"] == 5).all():
        raise ValueError(
            "Setiap konfigurasi CPU harus memiliki 5 measured runs."
        )

    # Simpan semua konfigurasi CPU.
    summary.to_csv(
        PROCESSED / "article_all_cpu_methods.csv",
        index=False
    )

    best = (
        summary.sort_values(["N", "median_ms"])
        .groupby("N", as_index=False)
        .first()
    )

    return best


def gpu_summary(df):
    """Menghitung median total dan komponen transfer GPU."""

    summary = summarize(df, ["N"])

    if not (summary["runs"] == 5).all():
        raise ValueError(
            "GPU awal harus mempunyai 5 measured runs per ukuran."
        )

    summary = summary.rename(
        columns={
            "runs": "gpu_runs",
            "median_ms": "gpu_initial_ms",
            "mean_ms": "gpu_initial_mean_ms",
            "std_ms": "gpu_initial_std_ms",
            "error_max": "gpu_error_max",
        }
    )

    # Hitung komponen secara terpisah.
    stages = (
        df.assign(
            transfer_share=(
                (df["h2d_ms"] + df["d2h_ms"])
                / df["time_ms"] * 100
            )
        )
        .groupby("N")
        .agg(
            gpu_h2d_median_ms=("h2d_ms", "median"),
            gpu_kernel_median_ms=("kernel_ms", "median"),
            gpu_d2h_median_ms=("d2h_ms", "median"),
            gpu_transfer_share_percent=("transfer_share", "median"),
        )
        .reset_index()
    )

    # Ini menghindari KeyError karena kolom komponen
    # dimasukkan secara eksplisit.
    return summary.merge(stages, on="N", how="left")


def repeat_summary(df, operation):
    """Ringkasan GPU repeat, hanya pada ukuran yang diulang."""

    repeat = df[
        (df["operation"] == operation) &
        (df["phase"] == "measured")
    ].copy()

    if repeat.empty:
        return pd.DataFrame(
            columns=[
                "N",
                "gpu_repeat_runs",
                "gpu_repeat_ms",
                "gpu_repeat_mean_ms",
                "gpu_repeat_std_ms",
                "gpu_repeat_cv_percent",
                "gpu_repeat_error_max",
            ]
        )

    result = summarize(repeat, ["N"])

    if not (result["runs"] == 15).all():
        raise ValueError(
            f"GPU repeat {operation} harus 15 runs per ukuran."
        )

    result["cv_percent"] = (
        result["std_ms"] / result["mean_ms"] * 100
    )

    return result.rename(
        columns={
            "runs": "gpu_repeat_runs",
            "median_ms": "gpu_repeat_ms",
            "mean_ms": "gpu_repeat_mean_ms",
            "std_ms": "gpu_repeat_std_ms",
            "cv_percent": "gpu_repeat_cv_percent",
            "error_max": "gpu_repeat_error_max",
        }
    )[
        [
            "N",
            "gpu_repeat_runs",
            "gpu_repeat_ms",
            "gpu_repeat_mean_ms",
            "gpu_repeat_std_ms",
            "gpu_repeat_cv_percent",
            "gpu_repeat_error_max",
        ]
    ]


def dataframe_to_markdown(df):
    """Membuat tabel Markdown tanpa library tabulate."""

    display = df.copy()

    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "-"
                )
            )

        elif pd.api.types.is_integer_dtype(display[column]):
            display[column] = display[column].map(
                lambda x: f"{x:,}".replace(",", ".")
            )

    headers = [str(column) for column in display.columns]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in display.itertuples(index=False, name=None):
        values = [str(value).replace("|", "\\|") for value in row]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def plot_execution(result, cpu_column, gpu_column, title, filename):
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        result["N"],
        result[cpu_column],
        marker="o",
        linewidth=2,
        label="CPU terbaik",
    )

    ax.plot(
        result["N"],
        result[gpu_column],
        marker="s",
        linewidth=2,
        label="GPU Tesla T4",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Ukuran data (N)")
    ax.set_ylabel("Median waktu eksekusi (ms)")
    ax.set_title(title)

    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_speedup(result, column, title, filename):
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        result["N"],
        result[column],
        marker="o",
        linewidth=2,
        label="GPU terhadap CPU terbaik",
    )

    ax.axhline(
        1,
        linestyle="--",
        label="Break-even (1x)",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Ukuran data (N)")
    ax.set_ylabel("Speedup")
    ax.set_title(title)

    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ==========================================================
# 3. ANALISIS FFT
# ==========================================================

def analyze_fft():

    print("\n1. MEMPROSES FFT CPU-GPU...")

    cpu = read_measured(
        CPU_FFT,
        "fft",
        expected_dataset="final_npz_a_fft",
    )

    gpu = read_measured(
        GPU_FFT,
        "fft",
        expected_dataset="final_npz",
    )

    repeat_all = pd.read_csv(GPU_REPEAT)

    repeat = repeat_all[
        (repeat_all["operation"] == "fft") &
        (repeat_all["phase"] == "measured")
    ].copy()

    cpu_best = best_cpu_configuration(cpu)

    cpu_best = cpu_best.rename(
        columns={
            "method": "cpu_best_method",
            "threads": "cpu_best_threads",
            "dataset": "cpu_dataset_tag",
            "median_ms": "cpu_best_ms",
            "mean_ms": "cpu_best_mean_ms",
            "std_ms": "cpu_best_std_ms",
            "error_max": "cpu_error_max",
        }
    )

    gpu = gpu_summary(gpu)
    repeated = repeat_summary(repeat_all, "fft")

    result = (
        cpu_best.merge(gpu, on="N", how="inner")
        .merge(repeated, on="N", how="left")
        .sort_values("N")
    )

    # Speedup = CPU / GPU
    result["speedup_gpu_initial"] = (
        result["cpu_best_ms"] / result["gpu_initial_ms"]
    )

    result["speedup_gpu_repeat"] = (
        result["cpu_best_ms"] / result["gpu_repeat_ms"]
    )

    result["winner_initial"] = result.apply(
        lambda row: (
            "GPU" if row["speedup_gpu_initial"] > 1
            else "CPU" if row["speedup_gpu_initial"] < 1
            else "Seimbang"
        ),
        axis=1,
    )

    result.to_csv(
        PROCESSED / "article_fft_results.csv",
        index=False,
    )

    plot_execution(
        result,
        "cpu_best_ms",
        "gpu_initial_ms",
        "Perbandingan Waktu Eksekusi FFT CPU dan GPU",
        "fft_cpu_gpu_execution.png",
    )

    plot_speedup(
        result,
        "speedup_gpu_initial",
        "Speedup FFT GPU terhadap CPU",
        "fft_cpu_gpu_speedup.png",
    )

    print("\nTABEL FFT:")
    print(
        result[
            [
                "N",
                "cpu_best_method",
                "cpu_best_threads",
                "cpu_best_ms",
                "gpu_initial_ms",
                "speedup_gpu_initial",
                "gpu_repeat_ms",
                "speedup_gpu_repeat",
                "winner_initial",
            ]
        ].to_string(index=False)
    )

    return result


# ==========================================================
# 4. ANALISIS KORELASI
# ==========================================================

def analyze_correlation():

    print("\n2. MEMPROSES KORELASI CPU-GPU...")

    cpu = read_measured(
        CPU_CORR,
        "correlation",
        expected_dataset="final_npz_b_tpl1024_1152",
    )

    gpu = read_measured(
        GPU_CORR,
        "correlation",
        expected_dataset="final_npz",
    )

    repeat_all = pd.read_csv(GPU_REPEAT)

    cpu_all = summarize(
        cpu,
        ["N", "method", "threads", "dataset"],
    )

    if not (cpu_all["runs"] == 5).all():
        raise ValueError(
            "Korelasi CPU harus memiliki 5 runs per konfigurasi."
        )

    cpu_all.to_csv(
        PROCESSED / "article_correlation_all_cpu_methods.csv",
        index=False,
    )

    # Sequential baseline.
    cpu_seq = (
        cpu_all[
            cpu_all["method"] == "seq_numba"
        ][["N", "median_ms"]]
        .rename(
            columns={"median_ms": "cpu_seq_ms"}
        )
    )

    # Konfigurasi CPU terbaik.
    cpu_best = (
        cpu_all.sort_values(["N", "median_ms"])
        .groupby("N", as_index=False)
        .first()
    )

    cpu_best = cpu_best.rename(
        columns={
            "method": "cpu_best_method",
            "threads": "cpu_best_threads",
            "dataset": "cpu_dataset_tag",
            "median_ms": "cpu_best_ms",
            "mean_ms": "cpu_best_mean_ms",
            "std_ms": "cpu_best_std_ms",
            "error_max": "cpu_error_max",
        }
    )

    # GPU awal dan komponen transfer.
    gpu = gpu_summary(gpu)

    # GPU repeat: tiga ukuran korelasi.
    repeated = repeat_summary(repeat_all, "correlation")

    result = (
        cpu_seq.merge(cpu_best, on="N", how="inner")
        .merge(gpu, on="N", how="inner")
        .merge(repeated, on="N", how="left")
        .sort_values("N")
    )

    result["speedup_gpu_initial"] = (
        result["cpu_best_ms"] / result["gpu_initial_ms"]
    )

    result["speedup_gpu_repeat"] = (
        result["cpu_best_ms"] / result["gpu_repeat_ms"]
    )

    result["winner_initial"] = result.apply(
        lambda row: (
            "GPU" if row["speedup_gpu_initial"] > 1
            else "CPU" if row["speedup_gpu_initial"] < 1
            else "Seimbang"
        ),
        axis=1,
    )

    result.to_csv(
        PROCESSED / "article_correlation_results.csv",
        index=False,
    )

    plot_execution(
        result,
        "cpu_best_ms",
        "gpu_initial_ms",
        "Perbandingan Waktu Eksekusi Korelasi CPU dan GPU",
        "correlation_cpu_gpu_execution.png",
    )

    plot_speedup(
        result,
        "speedup_gpu_initial",
        "Speedup Korelasi GPU terhadap CPU",
        "correlation_gpu_speedup.png",
    )

    print("\nTABEL KORELASI:")
    print(
        result[
            [
                "N",
                "cpu_best_method",
                "cpu_best_threads",
                "cpu_best_ms",
                "gpu_initial_ms",
                "speedup_gpu_initial",
                "gpu_repeat_ms",
                "speedup_gpu_repeat",
                "gpu_transfer_share_percent",
                "winner_initial",
            ]
        ].to_string(index=False)
    )

    return result


# ==========================================================
# 5. TABEL MARKDOWN ARTIKEL
# ==========================================================

def build_article_markdown(fft, corr):

    fft_table = fft[
        [
            "N",
            "cpu_best_method",
            "cpu_best_threads",
            "cpu_best_ms",
            "gpu_initial_ms",
            "speedup_gpu_initial",
            "winner_initial",
        ]
    ].copy()

    corr_table = corr[
        [
            "N",
            "cpu_best_method",
            "cpu_best_threads",
            "cpu_best_ms",
            "gpu_initial_ms",
            "speedup_gpu_initial",
            "gpu_repeat_ms",
            "speedup_gpu_repeat",
            "gpu_transfer_share_percent",
            "winner_initial",
        ]
    ].copy()

    lines = [
        "# HASIL DAN PEMBAHASAN EKSPERIMEN CPU-GPU",
        "",
        "## Tabel 1. Hasil benchmark FFT",
        "",
        dataframe_to_markdown(fft_table),
        "",
        "CPU FFT menggunakan fft_cpu_final_npz.csv dengan label "
        "dataset final_npz_a_fft.",
        "",
        "Anggota 2 telah mengonfirmasi penggunaan final.npz. "
        "Token SHA-256 pendek dalam label CSV masih perlu "
        "dijelaskan metode pembentukannya sebelum klaim "
        "verifikasi byte-level dicantumkan.",
        "",
        "## Tabel 2. Hasil benchmark korelasi",
        "",
        dataframe_to_markdown(corr_table),
        "",
        "Korelasi CPU menggunakan array b dan template "
        "b[1024:1152]. GPU menggunakan konfigurasi operasi "
        "yang sama menurut dokumentasi Anggota 3.",
        "",
        "## Metode perbandingan",
        "",
        "Speedup dihitung sebagai median waktu CPU terbaik "
        "dibagi median waktu total GPU.",
        "",
        "Waktu total GPU mencakup transfer H2D, operasi kernel, "
        "dan transfer D2H.",
        "",
        "Nilai speedup lebih besar dari satu menunjukkan GPU "
        "lebih cepat daripada CPU.",
        "",
        "## Catatan eksperimen",
        "",
        "- CPU dan GPU menggunakan perangkat yang berbeda.",
        "- GPU awal memiliki lima measured runs per skenario.",
        "- GPU pengulangan memiliki 15 measured runs pada "
        "kombinasi yang tersedia.",
        "- Hasil GPU awal dan pengulangan tidak dicampurkan.",
        "- Seluruh error yang masuk analisis harus di bawah 1e-4.",
        "- Konfigurasi CPU terbaik dipilih berdasarkan median "
        "tercepat di antara metode dan jumlah thread yang diuji.",
        "- CV korelasi GPU pada N=100.000 masih tinggi dan "
        "perlu dicatat sebagai variasi pengukuran.",
        "",
        "## Break-even berdasarkan ukuran yang diuji",
        "",
    ]

    # Interpretasi FFT.
    fft_winners = fft["winner_initial"].tolist()

    if fft_winners[0] == "CPU" and any(
        winner == "GPU" for winner in fft_winners[1:]
    ):
        first_gpu = fft.loc[
            fft["winner_initial"] == "GPU", "N"
        ].min()

        previous_cpu = fft.loc[
            (fft["N"] < first_gpu) &
            (fft["winner_initial"] == "CPU"), "N"
        ].max()

        lines.append(
            f"- FFT: CPU lebih cepat pada N={int(previous_cpu):,}; "
            f"GPU lebih cepat mulai N={int(first_gpu):,}. "
            "Titik crossover berada di antara kedua ukuran tersebut."
        )

    # Interpretasi korelasi.
    corr_winners = corr["winner_initial"].tolist()

    if all(winner == "GPU" for winner in corr_winners):
        smallest = int(corr["N"].min())

        lines.append(
            f"- Korelasi: GPU lebih cepat pada semua ukuran yang diuji, "
            f"termasuk N={smallest:,}. Titik crossover persis belum "
            "diketahui karena ukuran di bawahnya belum diuji."
        )

    else:
        lines.append(
            "- Korelasi: periksa kolom winner_initial untuk "
            "menentukan rentang crossover berdasarkan ukuran terukur."
        )

    output = PAPER / "table_hasil_eksperimen.md"

    output.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nMARKDOWN ARTIKEL:")
    print(output)


# ==========================================================
# 6. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 60)
    print("ANALISIS LENGKAP TABEL EKSPERIMEN CPU-GPU")
    print("=" * 60)

    # Validasi file utama sebelum analisis.
    required_files = [
        CPU_FFT,
        CPU_CORR,
        GPU_FFT,
        GPU_CORR,
        GPU_REPEAT,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"File wajib tidak ditemukan: {path}"
            )

    fft_result = analyze_fft()
    corr_result = analyze_correlation()

    build_article_markdown(fft_result, corr_result)

    print("\n" + "=" * 60)
    print("SEMUA PROSES BERHASIL")
    print("=" * 60)

    print("\nCSV:")
    print(PROCESSED / "article_fft_results.csv")
    print(PROCESSED / "article_correlation_results.csv")

    print("\nGRAFIK:")
    print(FIGURES / "fft_cpu_gpu_execution.png")
    print(FIGURES / "fft_cpu_gpu_speedup.png")
    print(FIGURES / "correlation_cpu_gpu_execution.png")
    print(FIGURES / "correlation_gpu_speedup.png")

    print("\nARTIKEL:")
    print(PAPER / "table_hasil_eksperimen.md")


if __name__ == "__main__":
    main()
