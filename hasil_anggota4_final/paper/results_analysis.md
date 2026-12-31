
# HASIL DAN ANALISIS PENELITIAN

## 1. Hasil Eksperimen CPU

Pengujian awal dilakukan menggunakan dataset
sintetis seed 2026.

Ukuran data:
- 10,000 sampel
- 100,000 sampel
- 1,000,000 sampel
- 10,000,000 sampel

Jumlah thread:
- 1
- 2
- 4
- 8

Pengulangan:
5 kali setiap skenario.

## 2. Hasil FFT CPU

Pada ukuran 10 juta sampel:

NumPy FFT:
665.5207 ms

SciPy FFT workers 1:
233.3047 ms

SciPy FFT workers 2:
320.5624 ms

SciPy FFT workers 4:
286.3088 ms

SciPy FFT workers 8:
286.1797 ms

Hasil awal menunjukkan bahwa SciPy workers 1
memberikan waktu tercepat pada ukuran tersebut.

Penambahan workers tidak selalu menghasilkan
percepatan pada satu FFT panjang.

## 3. Hasil Korelasi CPU

Pada ukuran 10 juta sampel:

1 thread:
5429.8446 ms

2 thread:
2910.8186 ms

4 thread:
1640.9474 ms

8 thread:
1140.9130 ms

Relative speedup pada 8 thread:
4.7592 kali.

Relative efficiency:
59.49%.

## 4. Validasi Kebenaran

Error maksimum FFT:
2.008e-7

Error maksimum korelasi:
2.261e-7

Batas error:
1e-4

Seluruh pengukuran awal memenuhi batas error.

## 5. Analisis GPU

Menunggu hasil Anggota 3.

## 6. Perbandingan CPU dan GPU

Menunggu data GPU dan verifikasi kesamaan
input eksperimen.

## 7. Break-even Point

Akan ditentukan setelah waktu CPU dan GPU
dibandingkan pada ukuran input yang sama.

## 8. Kesimpulan Sementara

Korelasi CPU menunjukkan peningkatan performa
ketika jumlah thread bertambah.

Sementara itu, FFT satu dimensi menunjukkan
bahwa penambahan workers tidak selalu
meningkatkan performa.

Hasil ini merupakan eksperimen pendahuluan
menggunakan data sintetis seed 2026 dan
belum merupakan kesimpulan final penelitian.
