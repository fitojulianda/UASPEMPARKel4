## II.C. Implementasi CPU Sekuensial dan Paralel

Implementasi pemrosesan sinyal RF pada CPU dilakukan menggunakan Python dengan tipe data `complex64`. Untuk mencegah terjadinya *oversubscription* serta memastikan pengukuran satu thread berjalan akurat, seluruh thread pustaka numerik dasar dikunci melalui variabel lingkungan `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, dan `MKL_NUM_THREADS=1`.

1. **Fast Fourier Transform (FFT):** Baseline sekuensial menggunakan `numpy.fft.fft(x)`. Implementasi paralel menggunakan `scipy.fft.fft(x, workers=p)` dengan variasi `p = 1, 2, 4, 8`. Karena parameter `workers` pada SciPy terutama membagi beberapa transformasi satu dimensi independen, eksperimen tambahan berupa *batch FFT* disertakan untuk mengamati perbedaan karakteristik paralelisme terhadap satu FFT panjang.
2. **Korelasi / Matched Filter:** Definisi matematis menggunakan korelasi kompleks valid `y[i] = sum(x[i+j] * conj(template[j]))` dengan panjang keluaran `N - M + 1`. Baseline sekuensial menggunakan fungsi Numba `@njit` satu thread serta `numpy.correlate` sebagai pembanding. Implementasi paralel menggunakan Numba `@njit(parallel=True)` dengan `prange` pada indeks keluaran sehingga setiap thread menulis ke lokasi memorinya masing-masing tanpa *race condition*. Jumlah thread aktif diatur secara eksplisit dari luar fungsi menggunakan `numba.set_num_threads(p)`.

## III.A. Catatan Analisis Strong Scaling CPU (Korelasi)

*(Catatan: Log saat ini menggunakan data sintetis `synthetic_seed2026`. Akan diperbarui bila diukur ulang pada dataset resmi terverifikasi).*

* **Pola:** Berdasarkan `results/processed/scaling_cpu.csv`, penambahan jumlah thread dari `p = 1` hingga `p = 8` secara konsisten menurunkan median waktu eksekusi korelasi pada seluruh ukuran sinyal. Pada ukuran terkecil (`N = 10⁴`), waktu turun dari `4,9108 ms` menjadi `1,2784 ms` (`S_rel = 3,8414×`). Pada ukuran terbesar (`N = 10⁷`), waktu turun dari `5.429,8446 ms` menjadi `1.140,9130 ms` (`S_abs = 4,8132×`, `S_rel = 4,7592×`).
* **Penyebab Teknis & Bukti:** Pada `N = 10⁴` dengan `p = 4`, efisiensi relatif (`E_rel`) turun ke `50,37%` disertai lonjakan nilai `Karp_Flatt` menjadi `0,3284`, yang mengindikasikan *overhead* pengelolaan thread cukup signifikan dibanding beban komputasi kecil. Sebaliknya, pada `N = 10⁷`, efisiensi relatif bertahan jauh lebih baik di `82,72%` (`p = 4`, `Karp_Flatt = 0,0696`) dan `59,49%` (`p = 8`, `Karp_Flatt = 0,0973`). Kenaikan nilai `Karp_Flatt` pada `p = 8` di seluruh ukuran mengonfirmasi adanya batas fraksi serial efektif dan kompetisi sumber daya/bandwidth memori saat jumlah thread mendekati kapasitas core fisik.
* **Rekomendasi Arsitektural:** Untuk beban korelasi CPU dengan ukuran `N ≥ 10⁶`, penggunaan `p = 8` thread memberikan waktu eksekusi tercepat, sedangkan `p = 4` menawarkan titik keseimbangan efisiensi terbaik (`E_rel > 81%`). Pada ukuran kecil (`N = 10⁴`), peningkatan jumlah thread memberikan keuntungan waktu absolut yang terbatas sehingga overhead paralelisasi perlu dipertimbangkan.

## Catatan Lingkungan Perangkat (Lengkapi Manual)
* **Host / Device:** `LAPTOP-IJO6QQSG` (`NUMBA_NUM_THREADS = 12`)
* **Mode Daya Laptop:** [Isi: mis. Best Performance / Balanced]
* **Status Charger:** [Isi: Terpasang / Baterai]
* **Thermal Throttling:** [Isi: Tidak teramati / Teramati]