# Draf artikel IEEE — GPU CuPy final

## Bab II. Implementasi dan metode pengukuran GPU

FFT maju dihitung menggunakan `cupy.fft.fft` pada NVIDIA Tesla T4 dengan CuPy. Korelasi kompleks menggunakan kernel `cupy.RawKernel` yang menghitung satu posisi keluaran per thread. Untuk sinyal x sepanjang N dan templat h sepanjang M, korelasi valid menghasilkan N−M+1 keluaran dengan y[i] = Σ(j=0 hingga M−1) x[i+j] conj(h[j]). Konjugasi diterapkan satu kali.

Berkas `final.npz` diverifikasi melalui SHA-256 sesuai acuan tim. FFT menggunakan array `a` dan korelasi menggunakan array `b`, keduanya bertipe complex64. Templat korelasi diambil dari `b[1024:1152]` dengan panjang 128 sampel. Pengujian menggunakan prefiks sinyal pada N = 10⁴, 10⁵, 10⁶, dan 10⁷. Hasil GPU dibandingkan dengan NumPy menggunakan galat relatif norma L2 dengan ambang 10⁻⁴. Jika norma acuan nol, digunakan norma selisih absolut.

CUDA events mencatat tahap transfer H2D, operasi, dan D2H. Waktu total diukur pada host dengan sinkronisasi GPU sebelum dan sesudah operasi. Setiap operasi dan ukuran memiliki lima pengulangan fase measured. Fase awal skenario dan pemanasan dikeluarkan dari statistik utama. Inisialisasi dan cache dapat memengaruhi waktu awal.

## Bab III. Hasil dan pembahasan GPU

Tabel berikut menyajikan median waktu total dalam milidetik dari lima pengulangan terukur per skenario.

| N | FFT (ms) | Korelasi (ms) |
|---:|---:|---:|
| 10.000 | 0,336 | 0,334 |
| 100.000 | 0,776 | 2,787 |
| 1.000.000 | 4,819 | 13,664 |
| 10.000.000 | 58,453 | 67,865 |

Sebanyak 40 pengukuran utama diperoleh, terdiri atas 20 FFT dan 20 korelasi. Galat relatif maksimum FFT adalah 2,95 × 10⁻⁷ dan korelasi 1,96 × 10⁻⁷. Keduanya berada di bawah ambang 10⁻⁴.

Pada 10 juta sampel, median H2D, operasi, dan D2H untuk FFT berturut-turut sebesar 21,845 ms, 2,627 ms, dan 32,377 ms. Untuk korelasi, nilainya sebesar 21,661 ms, 14,927 ms, dan 30,985 ms. Transfer mengambil porsi besar waktu pada ukuran tersebut. Kernel korelasi menjumlahkan 128 elemen untuk setiap posisi keluaran, sedangkan FFT menggunakan algoritme pustaka CuPy. Pengukuran ini belum memisahkan pengaruh bandwidth memori dan komputasi secara langsung.

Median setiap tahap dihitung secara terpisah sehingga jumlah median tahap dapat berbeda dari median total. CUDA events pada stream dapat mencakup jeda penjadwalan. Kesimpulan speedup CPU–GPU dan titik impas memerlukan log CPU final pada input, ukuran, serta definisi operasi yang sama. Gunakan waktu total GPU untuk perbandingan yang mencakup transfer.

## Sumber eksperimen

- gpu_final_fft.csv, fase measured
- gpu_final_corr.csv, fase measured

Sesuaikan nomor tabel dan gambar dengan naskah tim. Lengkapi perbandingan CPU–GPU dari log CPU final dan pengungkapan penggunaan AI sesuai ketentuan mata kuliah.
