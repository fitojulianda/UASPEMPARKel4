# RF Signal Parallel Computing (Topik A)

Proyek akselerasi pemrosesan sinyal RF (FFT dan korelasi sinyal I/Q `complex64`) pada CPU multi-core lokal dan GPU Google Colab T4.

## Persyaratan & Instalasi
- Python `3.11` (lihat `.python-version`)
- [`uv`](https://docs.astral.sh/uv/) untuk manajemen dependensi terkunci

```bash
uv sync --locked
```

## Struktur Proyek Utama
- `src/config.py` — Konfigurasi eksperimen bersama (`SEED=2026`, `complex64`, ukuran `10^4`–`10^7`, toleransi `1e-4`).
- `src/fft_cpu.py` — Implementasi `fft_sequential` (NumPy), `fft_parallel` (SciPy `workers`), dan `relative_error`.
- `src/rf.py` & `src/gpu.py` — Modul utama proyek RF untuk CPU dan GPU (CuPy).
- `bench/benchmark_fft.py` — Benchmark FFT CPU dengan warm-up, 5 pengulangan, dan ekspor ke `results/raw/fft_cpu.csv`.
- `bench/run.py` — Runner benchmark CPU/GPU utama.
- `bench/all.sh` — Otomatisasi satu perintah (BAB 16) untuk `data`, `demo`, `cpu`, `gpu`, `report`, dan `pack`.
- `tests/test_fft.py` & `tests/test_rf.py` — Pengujian kebenaran dan batas toleransi numerik (`< 1e-4`).
- `results/analyze.py` — Pengolahan hasil dan pembuatan grafik gabungan.

## Cara Menjalankan
### Pengujian Unit
```bash
uv run pytest -v
```

### Benchmark FFT CPU (Anggota 1)
```bash
uv run python -m bench.benchmark_fft
```
Output tersimpan di `results/raw/fft_cpu.csv` (100 baris: 4 ukuran × 5 metode/konfigurasi × 5 pengulangan).

### Otomatisasi Satu Perintah (`bench/all.sh`)
```bash
./bench/all.sh demo          # Uji cepat pada data latihan
./bench/all.sh cpu final     # Benchmark CPU penuh pada data final
./bench/all.sh pack final    # Buat paket distribusi Colab (colab_final.zip)
./bench/all.sh report final  # Analisis gabungan setelah GPU CSV masuk
```

## Keterbatasan GPU (Google Colab T4)
Pengukuran GPU dijalankan terpisah di Google Colab T4 menggunakan paket `colab_final.zip`. Skrip lokal tidak menjalankan komputasi GPU secara langsung. Setelah `results/final/gpu.csv` diperoleh dari Colab, salin ke folder `results/final/` lalu jalankan `./bench/all.sh report final`.

## Catatan Dataset
File dataset besar (`*.npz`, `*.npy`, `*.pkl`, `data/latihan/`, `data/verified/`) dan arsip `*.zip` tidak diunggah ke GitHub (diatur pada `.gitignore`). Bagikan dataset melalui media privat tim.
