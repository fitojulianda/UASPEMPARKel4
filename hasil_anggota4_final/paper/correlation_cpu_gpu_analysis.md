# Analisis Korelasi CPU vs GPU

Dataset CPU: final_npz_b_tpl1024_1152.
Dataset GPU: final_npz.
Keduanya menggunakan array b dan template b[1024:1152].
GPU menggunakan waktu total yang mencakup transfer dan operasi.

## Hasil perbandingan

|        N |   cpu_seq_median_ms |   cpu_seq_error_max | best_cpu_method   |   best_cpu_threads |   cpu_best_median_ms |   gpu_runs |   gpu_median_ms |   gpu_mean_ms |   gpu_std_ms |   gpu_h2d_median_ms |   gpu_kernel_median_ms |   gpu_d2h_median_ms |   gpu_error_max |   gpu_repeat_runs |   gpu_repeat_median_ms |   gpu_speedup_vs_cpu_seq |   gpu_speedup_vs_cpu_best |   gpu_transfer_median_ms |   gpu_transfer_share_percent |
|---------:|--------------------:|--------------------:|:------------------|-------------------:|---------------------:|-----------:|----------------:|--------------:|-------------:|--------------------:|-----------------------:|--------------------:|----------------:|------------------:|-----------------------:|-------------------------:|--------------------------:|-------------------------:|-----------------------------:|
|    10000 |              4.6463 |         1.8905e-07  | numba_prange      |                  8 |               1.5326 |          5 |        0.334417 |       1.53297 |      2.62485 |            0.183104 |               0.071648 |            0.059936 |     1.95598e-07 |                15 |               0.345243 |                  13.8937 |                   4.5829  |                 0.24304  |                      72.6757 |
|   100000 |             36.4328 |         1.88625e-07 | numba_prange      |                  8 |              12.5791 |          5 |        2.78695  |       4.1755  |      2.44683 |            0.313472 |               0.212384 |            0.339136 |     1.94978e-07 |                15 |               0.969984 |                  13.0727 |                   4.51358 |                 0.652608 |                      23.4166 |
|  1000000 |            361.18   |         1.86753e-07 | numba_prange      |                  8 |             100.252  |          5 |       13.6635   |      14.5334  |      3.59895 |            6.56291  |               1.50723  |            6.61523  |     1.93235e-07 |                15 |               5.92948  |                  26.4339 |                   7.33718 |                13.1781   |                      96.4476 |
| 10000000 |           3608.9    |         1.86829e-07 | numba_prange      |                  8 |             957.391  |          5 |       67.8648   |      70.9421  |      7.27249 |           21.6608   |              14.9268   |           30.9847   |     1.93388e-07 |               nan |             nan        |                  53.1778 |                  14.1073  |                52.6454   |                      77.574  |

## Interpretasi

- N=10,000: speedup GPU 4.583x. GPU lebih cepat daripada konfigurasi CPU terbaik.
- N=100,000: speedup GPU 4.514x. GPU lebih cepat daripada konfigurasi CPU terbaik.
- N=1,000,000: speedup GPU 7.337x. GPU lebih cepat daripada konfigurasi CPU terbaik.
- N=10,000,000: speedup GPU 14.107x. GPU lebih cepat daripada konfigurasi CPU terbaik.

Catatan: speedup dihitung menggunakan median waktu total.
Data GPU awal dan pengulangan dilaporkan terpisah.
Kesetaraan implementasi dan metode pengukuran perlu diperhatikan.