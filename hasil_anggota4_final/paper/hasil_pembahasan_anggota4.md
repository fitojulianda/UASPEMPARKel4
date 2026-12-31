# Hasil dan Pembahasan Eksperimen CPU–GPU

> **Draf untuk penyuntingan artikel IEEE.** Angka pada tabel di bawah berasal dari hasil benchmark yang telah dibagikan dan diolah dalam analisis Anggota 4. Periksa kembali konsistensi CSV mentah, skrip benchmark, dan konvensi penamaan sebelum naskah diserahkan.

## A. Lingkungan dan dasar perbandingan

Pengujian CPU dilakukan pada laptop Windows 11 dengan prosesor yang terdeteksi sebagai Intel Family 6 Model 186, 8 core fisik dan 12 logical processor, serta RAM 15,64 GiB. File metadata CPU mencatat Python 3.14.7. Model prosesor komersial spesifik tidak tercatat sehingga tidak dinyatakan lebih jauh.

Pengujian GPU menggunakan NVIDIA Tesla T4. Berkas `gpu_environment.txt` yang tersedia mendokumentasikan **sesi benchmark pengulangan**, dengan Linux 6.6.159+, Python 3.13.18, NumPy 2.4.6, CuPy 14.0.1, CUDA Runtime 13.0, CUDA Driver 13.0, NVIDIA Driver 580.82.07, dan VRAM sekitar 15 GiB. Metadata sesi pengulangan tersebut tidak boleh dianggap otomatis mewakili sesi benchmark GPU awal; untuk sesi awal yang tersedia, informasi yang terkonfirmasi hanya NVIDIA Tesla T4.

Dataset `final.npz` berisi array `a` dan `b`, masing-masing sepanjang 10.000.000 elemen bertipe `complex64`, serta metadata `mode=final`, `seed=2026`, dan `version=1.0.0`. Hash SHA-256 byte array yang dihitung Anggota 4 dari salinan `final.npz` adalah:

- Array `a`: `3255ee4812184801f4a5873ee1357a1ed300cb18bc083d006c19c0814dab9693`
- Array `b`: `76e274adc90f128ae7a347b2fd5f6cdc39c2ec6aed445101a91f1257dc1cd835`

Salinan `final.npz` Anggota 1 dan Anggota 2 menghasilkan hash array `a` dan `b` yang identik. Anggota 2 mengonfirmasi bahwa FFT final menggunakan `final.npz`; file FFT mencatat label `final_npz_a_fft`. Namun, token hash pendek pada label CSV (`9ee55e4e3be3`) belum dapat dipetakan ke hash byte array `a` di atas. Karena metode pembentukan token tersebut belum dijelaskan, klaim verifikasi byte-level untuk label FFT perlu dinyatakan sebagai belum direkonsiliasi.

Untuk FFT, CPU menggunakan NumPy FFT dan SciPy FFT dengan konfigurasi worker 1, 2, 4, dan 8. GPU menggunakan CuPy FFT. FFT GPU dihitung menggunakan waktu total yang mencakup transfer host-to-device (H2D), operasi GPU, dan transfer device-to-host (D2H).

Untuk korelasi, CPU menggunakan Numba sequential dan Numba parallel (`prange`). Konfigurasi CPU terbaik dipilih dari median tercepat di antara konfigurasi yang diuji. CPU dan GPU menggunakan array `b` dan template `b[1024:1152]` (panjang 128 sampel) menurut catatan eksperimen. Korelasi valid menghasilkan panjang keluaran `N-M+1`. Waktu total GPU mencakup H2D, kernel, dan D2H.

Statistik utama menggunakan median dari lima measured runs untuk benchmark GPU awal dan lima measured runs untuk setiap konfigurasi CPU. Pengulangan GPU berisi 15 measured runs hanya untuk empat kombinasi: korelasi pada N=10.000, 100.000, dan 1.000.000; serta FFT pada N=100.000. Hasil sesi awal dan sesi pengulangan dilaporkan terpisah, tidak digabungkan menjadi satu populasi pengukuran.

## B. Hasil dan pembahasan FFT

**Tabel 1. Median waktu eksekusi FFT CPU dan GPU**

| N | Konfigurasi CPU tercepat | Median CPU (ms) | Median GPU awal (ms) | Speedup GPU (CPU/GPU) | Pemenang pada ukuran teruji |
|---:|---|---:|---:|---:|---|
| 10.000 | SciPy, workers=1 | 0,0327 | 0,3359 | 0,097× | CPU |
| 100.000 | SciPy, workers=8 | 0,8362 | 0,7762 | 1,077× | GPU |
| 1.000.000 | SciPy, workers=8 | 11,4889 | 4,8194 | 2,384× | GPU |
| 10.000.000 | SciPy, workers=2 | 147,2035 | 58,4528 | 2,518× | GPU |

Speedup dihitung sebagai median waktu CPU terbaik dibagi median waktu total GPU. Nilai di atas satu berarti GPU lebih cepat; nilai di bawah satu berarti CPU lebih cepat. Pada N=10.000, CPU memiliki waktu median sekitar 3,07% dari waktu GPU (atau GPU sekitar 10,27 kali lebih lambat). Pada N=100.000, GPU mulai sedikit lebih cepat, dengan speedup 1,077×. Keunggulan GPU meningkat menjadi 2,384× pada satu juta sampel dan 2,518× pada sepuluh juta sampel.

Dengan demikian, **rentang crossover FFT pada ukuran yang diuji berada di antara 10.000 dan 100.000 sampel**. Titik crossover yang persis tidak dapat ditentukan dari empat ukuran diskret ini; diperlukan pengukuran tambahan pada ukuran di antara keduanya untuk memperkirakan titik tersebut secara lebih tepat. Pernyataan ini juga berlaku dengan asumsi input dan definisi operasi CPU–GPU konsisten.

Hasil CPU terbaik bukan selalu worker terbanyak. Workers=1 menjadi konfigurasi tercepat pada N=10.000, workers=8 pada N=100.000 dan satu juta, sedangkan workers=2 pada N=10 juta. Hal ini menunjukkan bahwa penambahan worker SciPy tidak menghasilkan percepatan monoton untuk satu transformasi panjang pada seluruh ukuran.

Pengulangan GPU untuk FFT hanya tersedia pada N=100.000. Median sesi awal sebesar 0,7762 ms dan median sesi pengulangan sebesar 0,5215 ms; berdasarkan perbandingan median kedua sesi, speedup GPU terhadap CPU terbaik pada N tersebut berubah dari 1,077× menjadi 1,603×. Karena ini berasal dari sesi berbeda, perbedaan tersebut tidak boleh ditafsirkan sebagai peningkatan yang disebabkan oleh perubahan algoritme tanpa bukti adanya perubahan implementasi.

## C. Hasil dan pembahasan korelasi

**Tabel 2. Median waktu eksekusi korelasi CPU dan GPU**

| N | Konfigurasi CPU terbaik | Median CPU (ms) | Median GPU awal (ms) | Speedup GPU awal | Median GPU ulang (ms) | Speedup GPU ulang |
|---:|---|---:|---:|---:|---:|---:|
| 10.000 | Numba `prange`, 8 thread | 1,5326 | 0,3344 | 4,583× | 0,3452 | 4,439× |
| 100.000 | Numba `prange`, 8 thread | 12,5791 | 2,7869 | 4,514× | 0,9700 | 12,968× |
| 1.000.000 | Numba `prange`, 8 thread | 100,2518 | 13,6635 | 7,337× | 5,9295 | 16,907× |
| 10.000.000 | Numba `prange`, 8 thread | 957,3912 | 67,8648 | 14,107× | — | — |

Pada benchmark awal, GPU lebih cepat daripada konfigurasi CPU terbaik untuk seluruh ukuran korelasi yang diuji. Speedup bertambah dari 4,583× pada N=10.000 menjadi 14,107× pada N=10.000.000. Pada ukuran terkecil yang diuji (10.000 sampel), GPU sudah lebih cepat; oleh karena itu, data ini tidak menentukan titik crossover yang persis, hanya menunjukkan bahwa crossover berada di bawah atau sama dengan ukuran terkecil yang diuji. Untuk mengetahui batas tersebut, pengujian dengan ukuran lebih kecil diperlukan.

Pengulangan GPU memberikan median tambahan untuk tiga ukuran korelasi. Speedup berdasarkan median pengulangan adalah 4,439×, 12,968×, dan 16,907× masing-masing pada N=10.000, 100.000, dan 1.000.000. Nilai ini hanya merupakan hasil sesi pengulangan dan tidak menggantikan hasil benchmark awal.

Pada N=100.000, pengulangan korelasi GPU menunjukkan variasi tinggi: koefisien variasi (CV) sekitar 62,42%. Pemeriksaan run-level memperlihatkan bahwa lonjakan terutama muncul pada durasi transfer H2D atau D2H, sementara waktu kernel lebih stabil (CV sekitar 3,02%). Karena itu, median lebih representatif daripada rata-rata untuk melaporkan waktu total pada skenario tersebut, dan variasi transfer perlu dicatat sebagai keterbatasan pengukuran.

**Tabel 3. Median komponen waktu korelasi GPU awal**

| N | H2D median (ms) | Kernel median (ms) | D2H median (ms) | Total median (ms) |
|---:|---:|---:|---:|---:|
| 10.000 | 0,1831 | 0,0716 | 0,0599 | 0,3344 |
| 100.000 | 0,3135 | 0,2124 | 0,3391 | 2,7869 |
| 1.000.000 | 6,5629 | 1,5072 | 6,6152 | 13,6635 |
| 10.000.000 | 21,6608 | 14,9268 | 30,9847 | 67,8648 |

Median komponen H2D, kernel, dan D2H dihitung secara terpisah sehingga jumlah ketiga median komponen tidak harus sama persis dengan median waktu total. Pada ukuran besar, komponen transfer memerlukan porsi waktu yang besar. Karena itu, membandingkan waktu kernel GPU saja dengan waktu total CPU akan menghasilkan perbandingan yang tidak setara. Analisis speedup dalam tabel menggunakan waktu total GPU.

## D. Akurasi numerik

Galat relatif maksimum yang dilaporkan untuk benchmark CPU dan GPU berada di bawah ambang proyek `1e-4`:

| Operasi | CPU: galat maksimum | GPU awal: galat maksimum | Ambang |
|---|---:|---:|---:|
| FFT | 2,008×10⁻⁷ | 2,952×10⁻⁷ | 1×10⁻⁴ |
| Korelasi | 1,891×10⁻⁷ | 1,956×10⁻⁷ | 1×10⁻⁴ |

Nilai galat tersebut mendukung bahwa keluaran numerik berada dalam toleransi yang ditetapkan. Galat maksimum pada pengulangan GPU adalah 2,475×10⁻⁷, juga di bawah ambang.

## E. Pembahasan umum

Hasil menunjukkan bahwa keunggulan GPU bergantung pada jenis operasi dan ukuran input. Untuk FFT, overhead transfer membuat CPU lebih cepat pada ukuran 10.000 sampel, sedangkan GPU unggul mulai ukuran 100.000 sampel dalam rentang yang diuji. Untuk korelasi, GPU lebih cepat pada seluruh ukuran yang diuji, dengan keunggulan yang meningkat seiring bertambahnya N. Perbedaan ini konsisten dengan beban komputasi korelasi yang meningkat bersama panjang sinyal dan panjang template, sementara implementasi GPU dapat memproses banyak posisi keluaran secara paralel.

Walaupun demikian, angka tersebut merupakan perbandingan antara laptop CPU dan NVIDIA Tesla T4 di lingkungan GPU terpisah, bukan perbandingan dua perangkat pada host yang sama. Selain perbedaan perangkat keras, versi Python, pustaka numerik, sistem operasi, dan kondisi runtime juga berbeda. Hasil karena itu menggambarkan performa konfigurasi eksperimen yang diuji, bukan klaim universal bahwa GPU selalu lebih cepat.

## F. Keterbatasan dan catatan reproduksibilitas

1. Model prosesor CPU spesifik tidak teridentifikasi secara lengkap dalam metadata yang tersedia; metadata hanya mencatat Intel Family 6 Model 186, 8 core fisik, dan 12 logical processor.
2. `gpu_environment.txt` yang tersedia mendokumentasikan sesi pengulangan GPU. Metadata perangkat lunak sesi GPU awal tidak lengkap.
3. Token hash pendek `9ee55e4e3be3` pada label CSV FFT CPU belum direkonsiliasi dengan SHA-256 byte array `a` yang dihitung Anggota 4 (`3255ee...`). Anggota 2 telah mengonfirmasi bahwa FFT menggunakan `final.npz`, tetapi metode pembentukan token tersebut masih perlu didokumentasikan.
4. Paket Anggota 2 yang diperiksa sebelumnya memiliki file bernama `benchmark_fft_cpu.py` yang pada salinan yang diperiksa justru mengarah ke `correlation_cpu.csv` dan memuat array `b`. Karena itu, skrip FFT pembangkit CSV yang benar perlu disimpan bersama hasil akhir untuk menjaga keterlacakan eksperimen.
5. Pengulangan GPU hanya mencakup tiga ukuran korelasi dan satu ukuran FFT. Pengulangan ini tidak menggantikan data awal dan tidak tersedia untuk N=10.000.000.
6. Korelasi GPU N=100.000 pada sesi pengulangan memiliki CV tinggi, terutama akibat fluktuasi waktu transfer. Semua run dipertahankan; tidak ada pencilan yang dihapus dari data mentah.
7. Titik break-even hanya dapat dibatasi berdasarkan ukuran sampel yang diuji. Penentuan titik persis memerlukan pengukuran tambahan di sekitar rentang crossover.

## G. Kesimpulan sementara

Pada konfigurasi yang diuji, GPU Tesla T4 memberikan percepatan yang substansial untuk korelasi, yaitu sekitar 4,58× hingga 14,11× dibandingkan konfigurasi CPU terbaik pada benchmark awal. Untuk FFT, CPU lebih cepat pada 10.000 sampel, sedangkan GPU lebih cepat pada 100.000 hingga 10.000.000 sampel dengan speedup sekitar 1,08× hingga 2,52×. Hasil ini menunjukkan bahwa pemilihan CPU atau GPU perlu mempertimbangkan ukuran input, biaya transfer data, dan karakteristik operasi.

Sebelum naskah difinalkan, pastikan skrip benchmark FFT yang benar disertakan, jelaskan token hash pendek pada CSV FFT, dan cocokkan tabel dengan CSV mentah final yang akan diserahkan.
