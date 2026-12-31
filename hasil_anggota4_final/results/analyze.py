
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# KONFIGURASI DIREKTORI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "results" / "raw" / "cpu"
OUT = ROOT / "results" / "processed"
FIG = ROOT / "results" / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

TOL = 1e-4
EXPECTED_RUNS = 5

SIZES = [10_000, 100_000, 1_000_000, 10_000_000]


# ==========================================
# MEMBACA DATA CPU
# ==========================================

def load_data():

    fft = pd.read_csv(RAW / "fft_cpu.csv")

    corr = pd.read_csv(
        RAW / "correlation_cpu.csv"
    )

    data = pd.concat(
        [fft, corr],
        ignore_index=True
    )

    return data


# ==========================================
# VALIDASI DATA
# ==========================================

def validate_data(data):

    required = [
        "operation",
        "method",
        "dataset",
        "N",
        "threads",
        "run",
        "phase",
        "time_ms",
        "error_relative"
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom CSV tidak tersedia: {missing}"
        )

    if data["dataset"].nunique() != 1:
        raise ValueError(
            "Identitas dataset tidak konsisten."
        )

    measured = data[
        data["phase"] == "measured"
    ].copy()

    if measured.empty:
        raise ValueError(
            "Data pengukuran utama tidak ditemukan."
        )

    if not measured["time_ms"].gt(0).all():
        raise ValueError(
            "Terdapat waktu pengukuran tidak valid."
        )

    if not measured["error_relative"].notna().all():
        raise ValueError(
            "Error relatif tidak lengkap."
        )

    max_error = measured[
        "error_relative"
    ].max()

    if not max_error < TOL:
        raise ValueError(
            f"Error maksimum {max_error} "
            f"melebihi batas {TOL}"
        )

    # Memastikan lima pengulangan
    counts = measured.groupby([
        "operation",
        "method",
        "N",
        "threads"
    ]).size()

    if not (counts == EXPECTED_RUNS).all():
        raise ValueError(
            "Ada skenario yang tidak memiliki "
            "tepat lima pengukuran."
        )

    print("VALIDASI DATA BERHASIL")
    print("Jumlah pengukuran:", len(measured))
    print("Error maksimum:", max_error)
    print("Dataset:", data["dataset"].iloc[0])

    return measured


# ==========================================
# STATISTIK DESKRIPTIF
# ==========================================

def calculate_statistics(data):

    summary = data.groupby([
        "operation",
        "method",
        "N",
        "threads"
    ]).agg(
        count=("time_ms", "count"),
        median_ms=("time_ms", "median"),
        mean_ms=("time_ms", "mean"),
        std_ms=("time_ms", "std"),
        min_ms=("time_ms", "min"),
        max_ms=("time_ms", "max"),
        max_error=("error_relative", "max"),
        peak_ram_mib=("peak_ram_mib", "max")
    ).reset_index()

    summary["throughput_msps"] = (
        summary["N"] / (1000 * summary["median_ms"])
    )

    summary.to_csv(
        OUT / "summary_cpu.csv",
        index=False
    )

    print("\nSTATISTIK CPU")
    print(summary.to_string(index=False))

    return summary


# ==========================================
# MENGHITUNG SPEEDUP DAN EFFICIENCY
# ==========================================

def calculate_scaling(summary):

    rows = []

    configurations = {

        "fft": {
            "baseline": "numpy_fft",
            "parallel": "scipy_fft"
        },

        "correlation": {
            "baseline": "seq_numba",
            "parallel": "numba_prange"
        }
    }

    for operation, config in configurations.items():

        subset = summary[
            summary["operation"] == operation
        ]

        for n in SIZES:

            # Waktu baseline sekuensial

            baseline_rows = subset[
                (subset["method"] == config["baseline"])
                & (subset["N"] == n)
            ]

            if baseline_rows.empty:
                raise ValueError(
                    f"Baseline {operation}, N={n} tidak ada."
                )

            baseline = float(
                baseline_rows["median_ms"].iloc[0]
            )

            # Waktu implementasi paralel satu thread

            parallel_rows = subset[
                (subset["method"] == config["parallel"])
                & (subset["N"] == n)
            ]

            t1_rows = parallel_rows[
                parallel_rows["threads"] == 1
            ]

            if t1_rows.empty:
                raise ValueError(
                    f"Baseline paralel {operation}, N={n} "
                    "tidak ditemukan."
                )

            t1 = float(
                t1_rows["median_ms"].iloc[0]
            )

            for row in parallel_rows.itertuples():

                p = int(row.threads)
                tp = float(row.median_ms)

                # Absolute speedup

                s_abs = baseline / tp

                # Relative speedup

                s_rel = t1 / tp

                # Efficiency

                e_abs = s_abs / p
                e_rel = s_rel / p

                # Karp-Flatt

                kf = (
                    (1 / s_rel - 1 / p)
                    / (1 - 1 / p)
                    if p > 1
                    else np.nan
                )

                rows.append({

                    "operation": operation,
                    "N": n,
                    "method": config["parallel"],
                    "threads": p,
                    "baseline_ms": baseline,
                    "parallel_ms": tp,
                    "S_abs": s_abs,
                    "S_rel": s_rel,
                    "E_abs": e_abs,
                    "E_rel": e_rel,
                    "Karp_Flatt": kf

                })

    scaling = pd.DataFrame(rows)

    scaling.to_csv(
        OUT / "scaling_cpu_generated.csv",
        index=False
    )

    print("\nHASIL SCALING CPU")
    print(scaling.to_string(index=False))

    return scaling


# ==========================================
# GRAFIK WAKTU EKSEKUSI
# ==========================================

def plot_execution_time(summary):

    for operation in ["fft", "correlation"]:

        subset = summary[
            summary["operation"] == operation
        ]

        plt.figure(figsize=(9, 6))

        for method, group in subset.groupby("method"):

            group = group.sort_values("N")

            plt.plot(
                group["N"],
                group["median_ms"],
                marker="o",
                label=method
            )

        plt.xscale("log")
        plt.yscale("log")

        plt.xlabel("Input Size (samples)")
        plt.ylabel("Median Execution Time (ms)")

        plt.title(
            f"CPU Execution Time - {operation.upper()}"
        )

        plt.grid(
            True,
            which="both",
            alpha=0.3
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIG / f"{operation}_time_cpu.png",
            dpi=300
        )

        plt.close()


# ==========================================
# GRAFIK SPEEDUP
# ==========================================

def plot_speedup(scaling):

    for operation, group in scaling.groupby("operation"):

        plt.figure(figsize=(9, 6))

        for n, subset in group.groupby("N"):

            subset = subset.sort_values("threads")

            plt.plot(
                subset["threads"],
                subset["S_rel"],
                marker="o",
                label=f"N={n:,}"
            )

        plt.plot(
            [1, 2, 4, 8],
            [1, 2, 4, 8],
            linestyle="--",
            label="Ideal speedup"
        )

        plt.xlabel("Number of Threads")
        plt.ylabel("Relative Speedup")

        plt.title(
            f"CPU Relative Speedup - {operation.upper()}"
        )

        plt.xticks([1, 2, 4, 8])
        plt.grid(alpha=0.3)
        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIG / f"{operation}_speedup_cpu.png",
            dpi=300
        )

        plt.close()


# ==========================================
# GRAFIK EFFICIENCY
# ==========================================

def plot_efficiency(scaling):

    for operation, group in scaling.groupby("operation"):

        plt.figure(figsize=(9, 6))

        for n, subset in group.groupby("N"):

            subset = subset.sort_values("threads")

            plt.plot(
                subset["threads"],
                subset["E_rel"] * 100,
                marker="o",
                label=f"N={n:,}"
            )

        plt.axhline(
            100,
            linestyle="--",
            label="Ideal efficiency"
        )

        plt.xlabel("Number of Threads")
        plt.ylabel("Relative Efficiency (%)")

        plt.title(
            f"CPU Efficiency - {operation.upper()}"
        )

        plt.xticks([1, 2, 4, 8])
        plt.grid(alpha=0.3)
        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIG / f"{operation}_efficiency_cpu.png",
            dpi=300
        )

        plt.close()


# ==========================================
# GRAFIK KARP-FLATT
# ==========================================

def plot_karp_flatt(scaling):

    for operation, group in scaling.groupby("operation"):

        plt.figure(figsize=(9, 6))

        for n, subset in group.groupby("N"):

            subset = subset.sort_values("threads")

            subset = subset[
                subset["threads"] > 1
            ]

            plt.plot(
                subset["threads"],
                subset["Karp_Flatt"],
                marker="o",
                label=f"N={n:,}"
            )

        plt.xlabel("Number of Threads")
        plt.ylabel("Karp-Flatt Metric")

        plt.title(
            f"Karp-Flatt - {operation.upper()}"
        )

        plt.xticks([2, 4, 8])
        plt.grid(alpha=0.3)
        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIG / f"{operation}_karp_flatt_cpu.png",
            dpi=300
        )

        plt.close()


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("RF SIGNAL PROCESSING - CPU ANALYSIS")
    print("=" * 60)

    data = load_data()

    measured = validate_data(data)

    summary = calculate_statistics(measured)

    scaling = calculate_scaling(summary)

    plot_execution_time(summary)

    plot_speedup(scaling)

    plot_efficiency(scaling)

    plot_karp_flatt(scaling)

    print("\n" + "=" * 60)
    print("ANALISIS CPU SELESAI")
    print("Hasil statistik:", OUT)
    print("Hasil grafik:", FIG)
    print("=" * 60)


if __name__ == "__main__":

    main()
