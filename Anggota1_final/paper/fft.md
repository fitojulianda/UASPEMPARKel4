# Analisis Performa Operasi FFT: Sekuensial, CPU Paralel, dan GPU Tesla T4

## 1. Ringkasan Eksekutif
Pengujian operasi Fast Fourier Transform (`fft`) dilakukan pada empat ukuran sampel ($N = 10^4, 10^5, 10^6, 10^7$) dengan total analisis gabungan 380 run dan error maksimum keseluruhan sebesar `5.11e-07`. Pada operasi `fft`, GPU NVIDIA Tesla T4 mulai melampaui performa CPU paralel terbaik pada rentang **10.000–100.000 sampel** (baik untuk waktu total maupun waktu kernel saja). Pada ukuran terbesar ($N = 10.000.000$), GPU Tesla T4 mencatatkan percepatan **3,20x** secara total dan **60,00x** jika hanya menghitung waktu eksekusi kernel.

## 2. Tabel Perbandingan Waktu Eksekusi
Seluruh nilai waktu dinyatakan dalam milidetik (ms). Kolom `ratio_total` adalah rasio `CPU terbaik / GPU total`, sedangkan `ratio_kernel` adalah `CPU terbaik / GPU kernel`.

| N (Sampel) | Sekuensial (ms) | CPU Terbaik (ms) | Thread Optimal | GPU Total (ms) | GPU Kernel (ms) | Rasio Total | Rasio Kernel | Error Maks |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 10.000 | 0,1521 | 0,0809 | 2 | 0,4584 | 0,1948 | 0,18x | 0,42x | 1,955e-07 |
| 100.000 | 1,6248 | 0,8795 | 2 | 0,7095 | 0,1562 | 1,24x | 5,63x | 2,462e-07 |
| 1.000.000 | 36,1577 | 11,9628 | 4 | 4,6027 | 0,4539 | 2,60x | 26,35x | 2,922e-07 |
| 10.000.000 | 434,6260 | 172,1741 | 4 | 53,7627 | 2,8698 | 3,20x | 60,00x | 2,941e-07 |

## 3. Analisis Temuan Utama
1. **Titik Impas (Break-Even Point):**
   - Pada $N = 10.000$, CPU paralel (2 thread) **5,67x lebih cepat** daripada GPU total (`0,0809 ms` vs `0,4584 ms`) karena ukuran data terlalu kecil untuk menutupi *overhead* peluncuran dan transfer memori GPU.
   - Titik impas tercapai pada rentang **$N = 10.000$ hingga $100.000$**. Di $N = 100.000$, GPU total sudah unggul **1,24x** (`0,7095 ms` vs `0,8795 ms`).

2. **Dampak Overhead Transfer Data (H2D dan D2H):**
   - Selisih besar antara `ratio_kernel` (**60,00x**) dan `ratio_total` (**3,20x**) pada $N = 10.000.000$ menunjukkan bahwa waktu eksekusi `fft` di GPU pada skenario *end-to-end* didominasi oleh transfer memori Host-to-Device (H2D) dan Device-to-Host (D2H).
   - Sebagai gambaran dari log benchmark: pada $N = 10.000.000$, waktu komputasi kernel hanya sekitar `2,8 ms`, sedangkan H2D dan D2H masing-masing berkisar `22 ms` dan `28–29 ms`.

3. **Skalabilitas CPU Paralel:**
   - Penambahan thread pada CPU mencapai titik optimal di **2 thread** untuk $N = 10^4\text{–}10^5$ dan meningkat ke **4 thread** untuk $N = 10^6\text{–}10^7$ (turun dari `434,63 ms` sekuensial menjadi `172,17 ms`).

4. **Akurasi Numerik:**
   - Seluruh pengujian `fft` lolos validasi dengan error maksimum pada rentang `1,955e-07` hingga `2,941e-07`, masih berada dalam batas toleransi komputasi *floating-point*.

## 4. Referensi Visualisasi
Seluruh grafik pendukung tersedia di direktori `results/final/`:
- Perbandingan waktu eksekusi: `results/final/fft_time.png`
- Throughput: `results/final/fft_throughput.png`
- Breakdown GPU (H2D, kernel, D2H): `results/final/fft_gpu.png`
- Speedup absolut & relatif: `results/final/fft_S_abs.png`, `results/final/fft_S_rel.png`
- Efisiensi absolut & relatif: `results/final/fft_E_abs.png`, `results/final/fft_E_rel.png`
- Faktor Karp-Flatt: `results/final/fft_KF.png`

## 5. Catatan Reprodusibilitas & Transparansi
- Eksekusi GPU dijalankan di Google Colab (NVIDIA Tesla T4, CuPy 14.3.0, CUDA 12090) dengan `seed = 2026` dan dataset RadioML yang identik dengan pengujian CPU.
- File `src/gpu.py` disesuaikan agar kompatibel dengan `bench/run.py` dan pustaka CUDA di Colab (penambahan `sync`, `noop`, `kernel`, dan 6 nilai *return* pada `execute()`), sehingga hash `tag` asli GPU (`c6ab7ad3258525a99f4a0b81bb922729927d0c87d12f6e2bc13c676c700d95a6`) berbeda dari `cpu.csv` (`c2eeb297bd5455afa61258790c384830a98725c07a4f059f63ba8f6f8893a729`). Data mentah asli sebelum penyamaan tag diarsipkan di `results/final/gpu_raw_tag.csv`.
