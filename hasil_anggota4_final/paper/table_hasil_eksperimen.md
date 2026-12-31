# HASIL DAN PEMBAHASAN EKSPERIMEN CPU-GPU

## Tabel 1. Hasil benchmark FFT

| N | cpu_best_method | cpu_best_threads | cpu_best_ms | gpu_initial_ms | speedup_gpu_initial | winner_initial |
| --- | --- | --- | --- | --- | --- | --- |
| 10.000 | scipy_fft | 1 | 0.0327 | 0.3359 | 0.0974 | CPU |
| 100.000 | scipy_fft | 8 | 0.8362 | 0.7762 | 1.0773 | GPU |
| 1.000.000 | scipy_fft | 8 | 11.4889 | 4.8194 | 2.3839 | GPU |
| 10.000.000 | scipy_fft | 2 | 147.2035 | 58.4528 | 2.5183 | GPU |

CPU FFT menggunakan fft_cpu_final_npz.csv dengan label dataset final_npz_a_fft.

Anggota 2 telah mengonfirmasi penggunaan final.npz. Token SHA-256 pendek dalam label CSV masih perlu dijelaskan metode pembentukannya sebelum klaim verifikasi byte-level dicantumkan.

## Tabel 2. Hasil benchmark korelasi

| N | cpu_best_method | cpu_best_threads | cpu_best_ms | gpu_initial_ms | speedup_gpu_initial | gpu_repeat_ms | speedup_gpu_repeat | gpu_transfer_share_percent | winner_initial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10.000 | numba_prange | 8 | 1.5326 | 0.3344 | 4.5829 | 0.3452 | 4.4392 | 72.6757 | GPU |
| 100.000 | numba_prange | 8 | 12.5791 | 2.7869 | 4.5136 | 0.9700 | 12.9684 | 91.1007 | GPU |
| 1.000.000 | numba_prange | 8 | 100.2518 | 13.6635 | 7.3372 | 5.9295 | 16.9074 | 88.6068 | GPU |
| 10.000.000 | numba_prange | 8 | 957.3912 | 67.8648 | 14.1073 | - | - | 77.9295 | GPU |

Korelasi CPU menggunakan array b dan template b[1024:1152]. GPU menggunakan konfigurasi operasi yang sama menurut dokumentasi Anggota 3.

## Metode perbandingan

Speedup dihitung sebagai median waktu CPU terbaik dibagi median waktu total GPU.

Waktu total GPU mencakup transfer H2D, operasi kernel, dan transfer D2H.

Nilai speedup lebih besar dari satu menunjukkan GPU lebih cepat daripada CPU.

## Catatan eksperimen

- CPU dan GPU menggunakan perangkat yang berbeda.
- GPU awal memiliki lima measured runs per skenario.
- GPU pengulangan memiliki 15 measured runs pada kombinasi yang tersedia.
- Hasil GPU awal dan pengulangan tidak dicampurkan.
- Seluruh error yang masuk analisis harus di bawah 1e-4.
- Konfigurasi CPU terbaik dipilih berdasarkan median tercepat di antara metode dan jumlah thread yang diuji.
- CV korelasi GPU pada N=100.000 masih tinggi dan perlu dicatat sebagai variasi pengukuran.

## Break-even berdasarkan ukuran yang diuji

- FFT: CPU lebih cepat pada N=10,000; GPU lebih cepat mulai N=100,000. Titik crossover berada di antara kedua ukuran tersebut.
- Korelasi: GPU lebih cepat pada semua ukuran yang diuji, termasuk N=10,000. Titik crossover persis belum diketahui karena ukuran di bawahnya belum diuji.