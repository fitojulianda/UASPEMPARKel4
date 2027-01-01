from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCALING_CSV = Path("results/processed/scaling_cpu.csv")
OUT_DIR = Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SCALING_CSV)
sizes = sorted(df["N"].unique())
threads = sorted(df["threads"].unique())

labels = {
    10_000: r"$N = 10^4$",
    100_000: r"$N = 10^5$",
    1_000_000: r"$N = 10^6$",
    10_000_000: r"$N = 10^7$",
}

# 1. Grafik Speedup Relatif (S_rel) vs Linear Ideal
plt.figure(figsize=(6.5, 4.2))
for n in sizes:
    sub = df[df["N"] == n].sort_values("threads")
    plt.plot(sub["threads"], sub["S_rel"], "o-", linewidth=2, markersize=6, label=labels.get(n, f"N={n}"))

plt.plot(threads, threads, "k--", linewidth=1.5, label="Ideal (Linear)")
plt.xticks(threads)
plt.xlabel("Jumlah Thread (p)", fontsize=10)
plt.ylabel("Speedup Relatif ($S_{rel}$)", fontsize=10)
plt.title("Strong Scaling: Speedup Relatif Korelasi CPU (Numba prange)", fontsize=10.5)
plt.grid(True, linestyle="--", alpha=0.35)
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / "corr_cpu_speedup.png", dpi=300)
plt.close()

# 2. Grafik Efisiensi Relatif (E_rel) & Karp-Flatt
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))

# Panel kiri: Efficiency
for n in sizes:
    sub = df[df["N"] == n].sort_values("threads")
    axes[0].plot(sub["threads"], sub["E_rel"], "o-", linewidth=2, markersize=5, label=labels.get(n, f"N={n}"))
axes[0].axhline(1.0, color="k", linestyle="--", linewidth=1.2, label="Ideal (1,0)")
axes[0].set_xticks(threads)
axes[0].set_xlabel("Jumlah Thread (p)", fontsize=9.5)
axes[0].set_ylabel("Efisiensi Relatif ($E_{rel}$)", fontsize=9.5)
axes[0].set_title("Efisiensi Relatif Korelasi CPU", fontsize=10)
axes[0].grid(True, linestyle="--", alpha=0.35)
axes[0].legend(fontsize=8)

# Panel kanan: Karp-Flatt
for n in sizes:
    sub = df[(df["N"] == n) & (df["threads"] > 1)].sort_values("threads")
    axes[1].plot(sub["threads"], sub["Karp_Flatt"], "s-", linewidth=2, markersize=5, label=labels.get(n, f"N={n}"))
axes[1].axhline(0.0, color="k", linestyle="--", linewidth=1.2, label="Ideal (0,0)")
axes[1].set_xticks([t for t in threads if t > 1])
axes[1].set_xlabel("Jumlah Thread (p)", fontsize=9.5)
axes[1].set_ylabel("Metrik Karp–Flatt (e)", fontsize=9.5)
axes[1].set_title("Metrik Karp–Flatt Korelasi CPU", fontsize=10)
axes[1].grid(True, linestyle="--", alpha=0.35)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / "corr_cpu_efficiency_kf.png", dpi=300)
plt.close()

print("Grafik berhasil disimpan ke:", OUT_DIR)