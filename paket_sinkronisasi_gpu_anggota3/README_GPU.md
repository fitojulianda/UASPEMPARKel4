# GPU CuPy - Anggota 3

## 1. Persiapan
Gunakan Google Colab dengan runtime GPU. Pilih Runtime > Change runtime type > T4 GPU jika tersedia. Jalankan nvidia-smi. CuPy biasanya tersedia di Colab. Jika import gagal, cocokkan paket CuPy dengan versi CUDA runtime yang tersedia. Hindari memasang beberapa varian CuPy sekaligus.

## 2. Data
Gunakan paket verified/ dari dosen. Jalankan skrip verifikasi tim dari repositori utama dengan python download_verified_datasets.py verify --topik A. Pastikan status [OK] dan SHA-256 sesuai. Siapkan iq_stream_10M_complex64.npy sebagai file lokal atau di Drive. Jika belum tersedia, minta Anggota 4. Jangan menganggap data sintetis sebagai data resmi.

## 3. Jalankan
Ekstrak isi paket ke root repositori tim, pertahankan struktur folder dan gabungkan perubahan dengan branch feature/gpu-cupy. Bila file sudah ada, tinjau perbedaannya bersama Anggota 1 sebelum menimpa. Dari root:

    python -m pytest tests/test_gpu.py -q
    python -m bench.benchmark_gpu --stream /content/drive/MyDrive/verified/iq_stream_10M_complex64.npy
    python -m results.plot_gpu

Sesuaikan lokasi data. Perintah kedua memerlukan 10 juta sampel complex64. Pengukuran dapat memakan waktu dan memori cukup besar. Simpan hasil sebelum sesi Colab berakhir. Notebook menyediakan urutan yang sama.

## 4. RadioML
Hanya gunakan pickle tepercaya dari dosen yang telah berstatus [OK]. Jalankan secara terpisah dengan hash acuan dosen:

    python -m bench.check_radioml /path/RML2016.10a_dict.pkl --sha256 HASH_ACUAN

Bila data atau hash belum tersedia, catat [LEWAT] beserta alasan dan laporkan ke tim.

## 5. Metode
FFT maju memakai normalisasi default CuPy. Korelasi valid memakai satu thread GPU per posisi keluaran dan menjumlahkan x[i+k] * conjugate(template[k]). Panjang hasil N-M+1. Kernel ini mengutamakan keterbacaan dan dapat dibatasi bandwidth atau panjang templat.
Pengukuran mencatat cold dan warmup per skenario serta lima measured. CUDA event mengukur H2D, operasi, D2H pada stream yang sama. Total diukur dengan perf_counter dan sinkronisasi. Inisialisasi proses dan kompilasi awal dapat terjadi saat uji kecil, sehingga cold di CSV berarti pengulangan pertama skenario, bukan cold start proses. CuFFT dapat menggunakan cache plan. Catat hal ini dalam artikel. Galat dihitung di luar pengukuran. Waktu tahap tidak harus tepat sama dengan total host. Kolom memori dibiarkan kosong karena belum diukur.

## 6. Serahkan
Kirim src/gpu_cupy.py, bench/benchmark_gpu.py, bench/check_radioml.py, bench/gpu_colab.ipynb, tests/test_gpu.py, results/plot_gpu.py, results/gpu_environment.txt, results/raw/gpu.csv, grafik dan paper/gpu.md. Target 40 baris measured (2 operasi x 4 ukuran x 5). Kirim hasil tes, tautan commit dan kendala kepada Anggota 1 dan 4. Kode ini belum diuji pada GPU dalam lingkungan penyusunan paket ini.
