"""Helper CLI untuk verifikasi SHA-256, freeze manifest, dan data sintetis."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

__version__ = "1.0.0"

N_IQ_SAMPLES = 10_000_000
N_SYNTH_FRAMES = 1000


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Menghitung hash SHA-256 dari sebuah file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_freeze(args: argparse.Namespace) -> None:
    topik = args.topik.upper()
    out_dir = Path(args.out) / f"topik_{topik.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # 1. Buat dataset FFT: iq_stream_10M_complex64.npy
    iq_path = out_dir / "iq_stream_10M_complex64.npy"
    if not iq_path.exists():
        i_comp = rng.standard_normal(N_IQ_SAMPLES, dtype=np.float32)
        q_comp = rng.standard_normal(N_IQ_SAMPLES, dtype=np.float32)
        iq_stream = (i_comp + 1j * q_comp).astype(np.complex64)
        np.save(iq_path, iq_stream, allow_pickle=False)
        print(f"Dibuat: {iq_path} ({iq_stream.shape}, {iq_stream.dtype})")

    # 2. Catat RadioML (mode final) atau buat frame sintetis (mode latihan)
    external_files: dict[str, dict[str, str]] = {}
    if args.radioml:
        rml_path = Path(args.radioml)
        if not rml_path.exists():
            raise FileNotFoundError(f"File RadioML tidak ditemukan: {rml_path}")
        external_files[rml_path.name] = {
            "sha256": sha256_file(rml_path),
        }
    else:
        frames_path = out_dir / "frames_sintetis_N2x128.npz"
        if not frames_path.exists():
            X = rng.standard_normal((N_SYNTH_FRAMES, 2, 128), dtype=np.float32)
            np.savez(frames_path, X=X)
            print(f"Dibuat: {frames_path} (X={X.shape}, {X.dtype})")

    manifest = {
        "topik": topik,
        "seed": args.seed,
        "script_version": __version__,
        "external_files": external_files,
    }

    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Manifest dibuat: {manifest_path}")


def cmd_verify(args: argparse.Namespace) -> None:
    topik = args.topik.upper()
    out_dir = Path(args.out) / f"topik_{topik.lower()}"
    manifest_path = out_dir / "dataset_manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest tidak ditemukan: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("topik") != topik:
        raise ValueError(f"Topik manifest tidak cocok: {manifest.get('topik')} != {topik}")
    if manifest.get("script_version") != __version__:
        raise ValueError(
            f"Versi script tidak cocok: {manifest.get('script_version')} != {__version__}"
        )

    iq_path = out_dir / "iq_stream_10M_complex64.npy"
    if not iq_path.exists():
        raise FileNotFoundError(f"File IQ tidak ditemukan: {iq_path}")

    for fname, meta in manifest.get("external_files", {}).items():
        fpath = out_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"File eksternal tidak ditemukan: {fpath}")
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise ValueError(f"Hash SHA-256 tidak cocok untuk {fname}")

    print(f"Verifikasi OK: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze manifest dan verifikasi SHA-256 dataset."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_freeze = sub.add_parser("freeze", help="Membuat dataset_manifest.json")
    p_freeze.add_argument("--seed", type=int, required=True)
    p_freeze.add_argument("--topik", type=str, required=True)
    p_freeze.add_argument("--out", type=str, required=True)
    p_freeze.add_argument("--radioml", type=str, default=None)
    p_freeze.set_defaults(func=cmd_freeze)

    p_verify = sub.add_parser("verify", help="Memverifikasi dataset_manifest.json")
    p_verify.add_argument("--topik", type=str, required=True)
    p_verify.add_argument("--out", type=str, required=True)
    p_verify.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
