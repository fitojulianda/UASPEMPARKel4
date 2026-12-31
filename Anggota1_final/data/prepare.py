import json
import pickle
import shutil
import subprocess
import sys
import tarfile

from pathlib import Path

import numpy as np

from data import download_verified_datasets as ds


SEED = 2026

N = 10_000_000

RML = "RML2016.10a_dict.pkl"

DATA = Path("data")


# ==========================================
# EKSTRAK DATASET RADIOML
# ==========================================

def source():

    p = DATA / "source" / RML

    if not p.exists():

        archive = (
            p.parent / "RML2016.10a.tar.bz2"
        )

        if not archive.exists():

            raise FileNotFoundError(
                "Arsip RadioML belum tersedia "
                "di data/source/"
            )

        with tarfile.open(
            archive,
            "r:bz2"
        ) as t:

            files = [

                f for f in t

                if f.isfile()
                and Path(f.name).name == RML

            ]

            if len(files) != 1:

                raise ValueError(
                    "Arsip harus memuat satu " + RML
                )

            with (
                t.extractfile(files[0]) as src,
                p.open("xb") as dst
            ):

                shutil.copyfileobj(
                    src,
                    dst
                )

    return p


# ==========================================
# FREEZE DAN VERIFIKASI
# ==========================================

def prepare(mode):

    if mode not in ("latihan", "final"):

        raise ValueError(
            "Gunakan latihan atau final."
        )

    resmi = mode == "final"

    base = DATA / (
        "verified" if resmi else "latihan"
    )

    d = base / "topik_a"

    mf = d / "dataset_manifest.json"

    cmd = [
        sys.executable,
        ds.__file__
    ]

    opts = [
        "--topik", "A",
        "--out", str(base)
    ]


    # Freeze hanya ketika belum ada manifest

    if not mf.exists():

        extra = (
            ["--radioml", str(source())]
            if resmi
            else []
        )

        subprocess.run(

            cmd + [
                "freeze",
                "--seed",
                str(SEED)
            ] + opts + extra,

            check=True

        )


    # Membaca manifest

    m = json.loads(
        mf.read_text(encoding="utf-8")
    )

    if (
        m["topik"],
        m["seed"],
        m["script_version"]
    ) != (
        "A",
        SEED,
        ds.__version__
    ):

        raise ValueError(
            "Topik, seed atau versi berbeda."
        )


    # Memeriksa RadioML

    if resmi:

        if RML not in m["external_files"]:

            raise ValueError(
                "Manifest final belum mencatat RadioML."
            )

        sha = m["external_files"][RML]["sha256"]

        if not (d / RML).exists():

            p = source()

            if ds.sha256_file(p) != sha:

                raise ValueError(
                    "Hash sumber berubah."
                )

            shutil.copyfile(
                p,
                d / RML
            )

        if ds.sha256_file(d / RML) != sha:

            raise ValueError(
                "Hash RadioML salah."
            )

    else:

        sha = "SINTETIS"


    # Verifikasi menggunakan program dosen

    subprocess.run(

        cmd + ["verify"] + opts,

        check=True

    )


    # ======================================
    # MEMBACA DATASET FFT
    # ======================================

    a = np.load(

        d / "iq_stream_10M_complex64.npy",

        allow_pickle=False

    )


    # ======================================
    # MEMBACA DATASET KORELASI
    # ======================================

    if resmi:

        with (d / RML).open("rb") as f:

            obj = pickle.load(
                f,
                encoding="latin1"
            )

        frames = np.concatenate([

            obj[k] for k in sorted(obj)

        ])

        del obj

    else:

        with np.load(

            d / "frames_sintetis_N2x128.npz",

            allow_pickle=False

        ) as z:

            frames = z["X"]


    if frames.shape[1:] != (2, 128):

        raise ValueError(
            "Bentuk frame tidak sesuai."
        )


    # Pengacakan deterministik

    rng = np.random.default_rng(SEED)

    ids = rng.choice(

        len(frames),

        (N + 127) // 128,

        replace=not resmi

    )

    z = frames[ids]


    # Konversi I/Q menjadi bilangan kompleks

    b = (

        z[:, 0] + 1j * z[:, 1]

    ).astype(np.complex64).ravel()[:N]


    # ======================================
    # PEMERIKSAAN INPUT
    # ======================================

    for x in (a, b):

        if x.shape != (N,):

            raise ValueError(
                "Panjang sinyal salah."
            )

        if x.dtype != np.complex64:

            raise ValueError(
                "Tipe data salah."
            )

        if not np.isfinite(x).all():

            raise ValueError(
                "Data mengandung NaN atau infinity."
            )


    # ======================================
    # MENYIMPAN PAKET INPUT
    # ======================================

    out = DATA / f"{mode}.npz"

    np.savez(

        out,

        a=a,

        b=b,

        seed=SEED,

        mode=mode,

        rml=sha,

        version=ds.__version__

    )


    print("=" * 60)

    print("DATASET BERHASIL DISIAPKAN")

    print("Mode:", mode)

    print("Jumlah sampel FFT:", len(a))

    print("Jumlah sampel korelasi:", len(b))

    print("Seed:", SEED)

    print("Versi generator:", ds.__version__)

    print("Tipe data:", a.dtype)

    print("SHA-256 RadioML:", sha)

    print("SHA-256 paket:", ds.sha256_file(out))

    print("Lokasi:", out)

    print("=" * 60)


if __name__ == "__main__":

    prepare(sys.argv[1])
