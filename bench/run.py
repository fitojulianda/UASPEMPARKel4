import os

# Penguncian thread sebelum import library

for key in (

    "OMP_NUM_THREADS",

    "OPENBLAS_NUM_THREADS",

    "MKL_NUM_THREADS",

    "BLIS_NUM_THREADS",

    "NUMEXPR_NUM_THREADS"

):

    os.environ[key] = "1"

os.environ["NUMBA_THREADING_LAYER"] = "workqueue"


import csv
import sys
import random
import platform
import hashlib
import resource

from pathlib import Path

from time import perf_counter, process_time

import numpy as np

import numba as nb

import psutil

from src.rf import (

    NS,
    PS,
    OPS,
    TOL,
    problem,
    reference,
    error,
    cpu,
    jobs

)


# ==========================================
# MEMBACA MODE EKSPERIMEN
# ==========================================

target, mode = sys.argv[1:]

if target not in ("cpu", "gpu"):

    raise ValueError(
        "Gunakan cpu atau gpu."
    )

if mode not in (
    "final",
    "latihan",
    "demo"
):

    raise ValueError(
        "Gunakan final, latihan atau demo."
    )


kind = (

    "latihan"

    if mode == "demo"

    else mode

)

path = Path(
    f"data/{kind}.npz"
)


# ==========================================
# MEMBACA INPUT DATASET
# ==========================================

with np.load(

    path,

    allow_pickle=False

) as z:

    a = z["a"]

    b = z["b"]

    if (

        str(z["mode"]) != kind

        or int(z["seed"]) != 2026

    ):

        raise ValueError(
            "Paket dataset salah."
        )

    if (

        (kind == "final")

        != (len(str(z["rml"])) == 64)

    ):

        raise ValueError(
            "Periksa asal data korelasi."
        )

    print("Generator:", z["version"])

    print("Seed:", z["seed"])

    print("RadioML:", z["rml"])


for signal in (a, b):

    if (

        signal.shape != (max(NS),)

        or signal.dtype != np.complex64

        or not np.isfinite(signal).all()

    ):

        raise ValueError(
            "Format input tidak valid."
        )


# ==========================================
# IDENTITAS DATA DAN KODE
# ==========================================

digest = hashlib.sha256()

for p in [

    path,

    Path("uv.lock"),

    Path("src/rf.py"),

    Path("src/gpu.py"),

    Path(__file__)

]:

    with p.open("rb") as fp:

        digest.update(

            hashlib.file_digest(

                fp,

                "sha256"

            ).digest()

        )

tag = digest.hexdigest()


# ==========================================
# INFORMASI HARDWARE
# ==========================================

print("=" * 60)

print("RF SIGNAL PROCESSING BENCHMARK")

print("=" * 60)

print("Target:", target)

print("Mode:", mode)

print("Tag:", tag)

print("OS:", platform.platform())

print("Python:", sys.version)

print(

    "GIL:",

    getattr(

        sys,

        "_is_gil_enabled",

        lambda: True

    )()

)

print(

    "Physical Core:",

    psutil.cpu_count(logical=False)

)

print(

    "Logical Core:",

    os.cpu_count()

)

print(

    "RAM GiB:",

    psutil.virtual_memory().total / 2**30

)


limit = min(

    len(os.sched_getaffinity(0)),

    nb.config.NUMBA_NUM_THREADS

)

ps = [

    p for p in PS

    if p <= limit

]


if (

    target == "cpu"

    and mode != "demo"

    and 8 not in ps

):

    raise ValueError(

        "Eksperimen lengkap memerlukan "

        "akses 8 thread CPU."

    )


# ==========================================
# MENYIAPKAN CSV
# ==========================================

out = Path("results") / mode

out.mkdir(

    parents=True,

    exist_ok=True

)

rng = random.Random(2026)

op = "setup"

n = 0


csv_path = out / f"{target}.csv"

f = csv_path.open(

    "w" if mode == "demo" else "x",

    newline="",

    encoding="utf-8"

)

w = csv.writer(f)

w.writerow([

    "tag",

    "mode",

    "op",

    "N",

    "method",

    "p",

    "phase",

    "run",

    "ms",

    "h2d",

    "kernel",

    "d2h",

    "cpu_ratio",

    "rss_MiB",

    "pool_MiB",

    "err",

    "dtype",

    "peak"

])


# ==========================================
# MENGUKUR COLD START
# ==========================================

def timed(

    label,

    fn,

    sync=lambda: None,

    r=0

):

    sync()

    start = perf_counter()

    value = fn()

    sync()

    ms = (

        perf_counter() - start

    ) * 1000

    w.writerow([

        tag,

        mode,

        op,

        n,

        target,

        0,

        label,

        r,

        ms

    ] + [""] * 9)

    f.flush()

    print(

        label,

        round(ms, 5),

        "ms"

    )

    return value


# ==========================================
# PERSIAPAN GPU
# ==========================================

if target == "gpu":

    from src.gpu import (

        cp,

        build,

        sync,

        kernel,

        noop

    )


    def init_gpu():

        cp.empty(1)

        cp.cuda.Device().synchronize()


    timed(

        "context",

        init_gpu

    )

    name = (

        cp.cuda.runtime

        .getDeviceProperties(0)["name"]

    )

    print("GPU:", name)

    print("CuPy:", cp.__version__)

    print(

        "CUDA:",

        cp.cuda.runtime.runtimeGetVersion()

    )


    if (

        mode == "final"

        and "T4" not in str(name)

    ):

        raise ValueError(
            "Gunakan GPU T4."
        )


    timed(

        "compile",

        kernel.compile,

        sync

    )


    def launch():

        noop(

            (1,),

            (1,),

            ()

        )


    timed(

        "launch_first",

        launch,

        sync

    )


    for r in range(1, 6):

        timed(

            "launch_sync",

            launch,

            sync,

            r

        )


# ==========================================
# PERSIAPAN CPU
# ==========================================

else:

    nb.set_num_threads(1)

    for m in ("loop", "par"):

        timed(

            "jit_" + m,

            lambda: cpu(

                b[:512],

                b[:128].copy(),

                m,

                1

            )

        )


# ==========================================
# EKSPERIMEN UTAMA
# ==========================================

def scenario(op, n):

    print("\n" + "=" * 60)

    print("Operasi:", op)

    print("Jumlah sampel:", n)

    print("=" * 60)


    x, h = problem(

        a,

        b,

        op,

        n

    )


    # Referensi tidak masuk waktu inti

    ref = reference(x, h)


    if target == "gpu":

        execute = build(

            x,

            h,

            timed

        )

        methods = [

            ("gpu", 0)

        ]

    else:

        methods = jobs(

            op,

            ps

        )


    # 1 first run
    # 1 warm-up
    # 5 pengulangan utama

    for j in range(7):

        if j == 0:

            phase = "first"

        elif j == 1:

            phase = "warmup"

        else:

            phase = "run"


        rng.shuffle(methods)


        for m, p in methods:

            h2d = None

            k = None

            d2h = None

            pool = None

            ratio = None


            # GPU

            if m == "gpu":

                (

                    y,

                    ms,

                    h2d,

                    k,

                    d2h,

                    pool

                ) = execute()


            # CPU

            else:

                nb.set_num_threads(p)

                c = process_time()

                start = perf_counter()

                y = cpu(

                    x,

                    h,

                    m,

                    p

                )

                ms = (

                    perf_counter() - start

                ) * 1000

                ratio = (

                    (process_time() - c)

                    * 1000 / ms

                )


            # Peak RSS proses Linux

            rss = (

                resource.getrusage(

                    resource.RUSAGE_SELF

                ).ru_maxrss

                / 1024

            )


            # Validasi hasil

            e = error(

                ref,

                y

            )


            if h is not None:

                peak = int(

                    np.argmax(abs(y))

                )

            else:

                peak = None


            run_number = max(

                0,

                j - 1

            )


            # Menulis hasil

            w.writerow([

                tag,

                mode,

                op,

                n,

                m,

                p,

                phase,

                run_number,

                ms,

                h2d,

                k,

                d2h,

                ratio,

                rss,

                pool,

                e,

                y.dtype,

                peak

            ])

            f.flush()


            print(

                f"{phase:8s} "

                f"metode={m:6s} "

                f"p={p} "

                f"run={run_number} "

                f"waktu={ms:.5f} ms "

                f"error={e:.3e}",

                flush=True

            )

            del y


            if not e < TOL:

                raise ArithmeticError(

                    (op, n, m, p, e)

                )


    print(

        "LOLOS",

        op,

        n,

        flush=True

    )


# ==========================================
# MENJALANKAN SELURUH SKENARIO
# ==========================================

try:

    sizes = (

        NS[:1]

        if mode == "demo"

        else NS

    )

    for n in sizes:

        for op in OPS:

            scenario(

                op,

                n

            )

finally:

    f.close()


print("=" * 60)

print("EKSPERIMEN SELESAI")

print("Hasil:", csv_path)

print("=" * 60)
