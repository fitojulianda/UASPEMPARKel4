import sys

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.rf import (

    OPS,

    NS,

    PS,

    TOL,

    jobs

)


# ==========================================
# MEMBACA HASIL
# ==========================================

mode = sys.argv[1]

if mode not in ("latihan", "final"):

    raise ValueError(
        "Gunakan latihan atau final."
    )

d = Path("results") / mode

raw = pd.concat([

    pd.read_csv(d / f"{k}.csv")

    for k in ("cpu", "gpu")

], ignore_index=True)


# Memeriksa kesamaan input dan kode

if (

    raw.tag.isna().any()

    or raw.tag.nunique() != 1

    or not raw["mode"].eq(mode).all()

):

    raise ValueError(

        "Input atau kode CPU dan GPU berbeda."

    )


# Mengambil lima run utama

z = raw[

    raw.phase == "run"

].copy()


valid = raw[

    raw.phase.isin([

        "first",

        "warmup",

        "run"

    ])

]


if (

    not valid.err.lt(TOL).all()

    or not z.ms.gt(0).all()

):

    raise ValueError(
        "Waktu atau error tidak valid."
    )


gpu = z[

    z.method == "gpu"

]


if not (

    gpu[[

        "h2d",

        "kernel",

        "d2h"

    ]] > 0

).all().all():

    raise ValueError(
        "Periksa CUDA Event."
    )


# ==========================================
# MEMERIKSA 380 PENGUKURAN
# ==========================================

keys = [

    "op",

    "N",

    "method",

    "p"

]


expected = {

    (op, n, m, p, r)

    for op in OPS

    for n in NS

    for m, p in jobs(op) + [("gpu", 0)]

    for r in range(1, 6)

}


actual = list(

    z[keys + ["run"]]

    .itertuples(index=False, name=None)

)


if (

    len(actual) != len(expected)

    or set(actual) != expected

):

    raise ValueError(

        "Run kurang, duplikat, "

        "atau skenario salah."

    )


# ==========================================
# THROUGHPUT
# ==========================================

z["Msps"] = (

    z.N / (1000 * z.ms)

)

z["kernel_Msps"] = (

    z.N / (1000 * z.kernel)

)


# ==========================================
# STATISTIK
# ==========================================

cols = [

    "ms",

    "h2d",

    "kernel",

    "d2h",

    "Msps",

    "kernel_Msps",

    "cpu_ratio"

]

g = z.groupby(keys)

s = g[cols].agg([

    "median",

    "mean",

    "std"

])

s.columns = [

    "_".join(col)

    for col in s.columns

]


s = s.join(

    g[[

        "err",

        "rss_MiB",

        "pool_MiB"

    ]].max()

)


s.to_csv(

    d / "summary.csv"

)


# Menyimpan cold-start

raw[

    raw.phase != "run"

].to_csv(

    d / "startup.csv",

    index=False

)


# ==========================================
# FUNGSI MENYIMPAN GRAFIK
# ==========================================

def save(name, x, y):

    plt.xlabel(x)

    plt.ylabel(y)

    plt.grid(

        alpha=0.2,

        which="both"

    )

    plt.legend(fontsize=8)

    plt.tight_layout()

    plt.savefig(

        d / (name + ".png"),

        dpi=300

    )

    plt.close()


# ==========================================
# SPEEDUP DAN KARP-FLATT
# ==========================================

rows = []

comp = []


for op in OPS:

    for n in NS:

        tab = s.loc[(op, n)]

        med = tab.ms_median


        # Baseline absolut

        seq = med.loc["numpy", 1]

        if op == "corr":

            seq = min(

                seq,

                med.loc["loop", 1]

            )


        # T1 relatif

        t = med.loc["par"]


        # CPU multi-core terbaik

        best = int(

            t.loc[[2, 4, 8]].idxmin()

        )


        gpu = tab.loc[

            ("gpu", 0)

        ]


        # Perbandingan CPU dan GPU

        comp.append([

            op,

            n,

            seq,

            best,

            t[best],

            gpu.ms_median,

            gpu.kernel_median,

            t[best] / gpu.ms_median,

            t[best] / gpu.kernel_median

        ])


        # Estimasi fraksi serial p=2

        f2 = (

            2 * t[2] / t[1] - 1

        )


        for p in PS:

            # Absolute speedup

            sa = seq / t[p]


            # Relative speedup

            sr = t[1] / t[p]


            # Karp-Flatt

            if p > 1:

                kf = (

                    1 / sr - 1 / p

                ) / (

                    1 - 1 / p

                )

            else:

                kf = np.nan


            # Prediksi Amdahl

            if 0 <= f2 <= 1:

                pred = 1 / (

                    f2 + (1 - f2) / p

                )

            else:

                pred = np.nan


            rows.append([

                op,

                n,

                p,

                sa,

                sr,

                sa / p,

                sr / p,

                kf,

                pred

            ])


# ==========================================
# MENYIMPAN HASIL SCALING
# ==========================================

q = pd.DataFrame(

    rows,

    columns=[

        "op",

        "N",

        "p",

        "S_abs",

        "S_rel",

        "E_abs",

        "E_rel",

        "KF",

        "Amdahl"

    ]

)


q.to_csv(

    d / "scaling.csv",

    index=False

)


# ==========================================
# MENYIMPAN HASIL CPU VS GPU
# ==========================================

c = pd.DataFrame(

    comp,

    columns=[

        "op",

        "N",

        "seq",

        "best_p",

        "cpu",

        "total",

        "kernel",

        "ratio_total",

        "ratio_kernel"

    ]

)

c.to_csv(

    d / "cross.csv",

    index=False

)


# ==========================================
# GRAFIK WAKTU DAN THROUGHPUT
# ==========================================

for op in OPS:

    tab = c[

        c.op == op

    ].reset_index(drop=True)


    labels = {

        "seq": "Sequential",

        "cpu": "Best Multi-Core CPU",

        "total": "GPU with Transfer",

        "kernel": "GPU Kernel Only"

    }


    for var in ("time", "throughput"):

        plt.figure(figsize=(7, 4.5))

        plt.title(

            f"{op.upper()} - {var.title()}"

        )


        for col in (

            "seq",

            "cpu",

            "total",

            "kernel"

        ):

            if var == "time":

                v = tab[col]

            else:

                v = tab.N / (

                    1000 * tab[col]

                )


            line, = plt.loglog(

                tab.N,

                v,

                "o-",

                linewidth=2,

                label=labels[col]

            )


            # Break-even point

            if (

                var == "time"

                and col in ("total", "kernel")

            ):

                win = v < tab.cpu


                if not win.any():

                    print(

                        op,

                        col,

                        "GPU belum unggul"

                    )


                for i in range(len(tab)):

                    if (

                        win[i]

                        and (

                            i == 0

                            or not win[i - 1]

                        )

                    ):

                        color = line.get_color()

                        plt.scatter(

                            NS[i],

                            v[i],

                            s=160,

                            facecolors="none",

                            edgecolors=color

                        )


                        if i > 0:

                            plt.axvspan(

                                NS[i - 1],

                                NS[i],

                                color=color,

                                alpha=0.08

                            )

                            print(

                                op,

                                col,

                                "Rentang titik impas:",

                                NS[i - 1],

                                NS[i]

                            )

                        else:

                            print(

                                op,

                                col,

                                "GPU unggul sejak "

                                "ukuran terkecil."

                            )


        save(

            op + "_" + var,

            "N (samples)",

            "Time (ms)"

            if var == "time"

            else "Throughput (MSps)"

        )


    # ======================================
    # GRAFIK SPEEDUP DAN EFFICIENCY
    # ======================================

    for key in (

        "S_abs",

        "S_rel",

        "E_abs",

        "E_rel",

        "KF"

    ):

        plt.figure(figsize=(7, 4.5))

        plt.title(

            f"{op.upper()} - {key}"

        )


        for n, v in q[

            q.op == op

        ].groupby("N"):

            line, = plt.plot(

                v.p,

                v[key],

                "o-",

                label=f"N={n}"

            )


            if key == "S_rel":

                plt.plot(

                    v.p,

                    v.Amdahl,

                    "--",

                    color=line.get_color(),

                    label=f"Amdahl {n}"

                )


        if key.startswith("S"):

            plt.plot(

                PS,

                PS,

                "k:",

                label="Ideal"

            )


        if key.startswith("E"):

            plt.axhline(

                1,

                ls=":",

                color="black",

                label="Ideal"

            )


        plt.xticks(PS)

        save(

            op + "_" + key,

            "CPU Threads",

            key

        )


    # ======================================
    # GRAFIK KOMPONEN GPU
    # ======================================

    u = z[

        (z.op == op)

        & (z.method == "gpu")

    ]

    u.groupby("N")[[

        "h2d",

        "kernel",

        "d2h"

    ]].median().plot.bar(

        rot=0,

        logy=True,

        figsize=(7, 4.5)

    )

    plt.title(

        f"{op.upper()} GPU Time Components"

    )

    save(

        op + "_gpu",

        "N (samples)",

        "Median (ms)"

    )


# ==========================================
# GRAFIK MEMORI CPU
# ==========================================

z.assign(

    host=np.where(

        z.method == "gpu",

        "Colab",

        "Laptop"

    )

).groupby([

    "N",

    "host"

]).rss_MiB.max().unstack().plot(

    logx=True,

    marker="o"

)

plt.title("Cumulative Peak Host RSS")

save(

    "ram",

    "N (samples)",

    "Peak RSS (MiB)"

)


# ==========================================
# GRAFIK MEMORI GPU
# ==========================================

z[

    z.method == "gpu"

].groupby([

    "N",

    "op"

]).pool_MiB.max().unstack().plot(

    logx=True,

    marker="o"

)

plt.title("CuPy Memory Pool Snapshot")

save(

    "pool",

    "N (samples)",

    "Used GPU Pool Memory (MiB)"

)


# ==========================================
# RINGKASAN OTOMATIS
# ==========================================

print("\n" + "=" * 60)

print("HASIL ANALISIS")

print("=" * 60)

print("Jumlah run:", len(z))

print("Error maksimum:", z.err.max())

print()

print(c.to_string(index=False))


for row in c.itertuples():

    print("\n" + "-" * 60)

    print(

        f"Operasi {row.op.upper()} "

        f"N = {row.N:,}"

    )

    print(

        f"CPU terbaik: "

        f"{row.best_p} thread"

    )

    print(

        f"CPU: {row.cpu:.5f} ms"

    )

    print(

        f"GPU total: {row.total:.5f} ms"

    )

    print(

        f"GPU kernel: {row.kernel:.5f} ms"

    )


    if row.ratio_total > 1:

        print(

            f"GPU total lebih cepat "

            f"{row.ratio_total:.3f} kali."

        )

    elif row.ratio_total < 1:

        print(

            f"CPU lebih cepat "

            f"{1 / row.ratio_total:.3f} kali."

        )

    else:

        print("Median waktu sama.")


    if (

        row.kernel < row.cpu

        and row.total >= row.cpu

    ):

        print(

            "Kernel GPU lebih cepat, tetapi "

            "keunggulannya hilang ketika "

            "seluruh proses dihitung."

        )


print("\nANALISIS SELESAI")

print("Hasil tersimpan di:", d)
