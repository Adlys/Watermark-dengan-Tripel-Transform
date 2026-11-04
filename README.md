# Image Watermarking DCT-DWT-SVD (Konversi MATLAB ke Python)

Implementasi **watermarking citra digital** berbasis kombinasi **DCT (Discrete Cosine Transform)**, **DWT (Discrete Wavelet Transform)**, dan **SVD (Singular Value Decomposition)**. Proyek ini mengonversi kode MATLAB menjadi Python (OpenCV, NumPy, PyWavelets, Matplotlib), lalu menambahkan pengujian ketahanan terhadap berbagai serangan.

## Ringkasan

Sebuah watermark biner disisipkan ke dalam citra host grayscale tanpa mengubah tampilannya secara berarti. Watermark kemudian diekstrak kembali, baik dari citra asli hasil penyisipan maupun dari citra yang sudah diserang, untuk menguji seberapa tahan watermark tersebut.

Proyek ini mencakup:

- Penyisipan (embedding) watermark
- Enam sampai tujuh jenis serangan pada citra
- Ekstraksi (recovery) watermark
- Pengukuran kualitas citra dan ketahanan watermark (MSE, PSNR, NCC, CC)
- Visualisasi tiap tahapan proses

## Metode

### Tahap penyisipan (embedding)

1. Baca citra host, ubah ke grayscale, lalu bagi menjadi blok **8×8**.
2. Terapkan **DCT** pada tiap blok, lalu ambil **koefisien DC** dan susun menjadi matriks `matrikDC`.
3. Terapkan **DWT** (wavelet `db1` / Haar) pada `matrikDC` untuk mendapatkan subband **LL, LH, HL, HH**.
4. Terapkan **SVD** pada subband LL: `LL = U · S · Vᵀ`.
5. Terapkan SVD pada watermark biner untuk mendapatkan nilai singular `Sm`.
6. Sisipkan watermark pada nilai singular host:

   ```
   Se  = Sll + k · Sm
   LLm = U · diag(Se) · Vᵀ
   ```

7. Lakukan inverse DWT, ganti koefisien DC tiap blok dengan nilai baru, lalu lakukan inverse DCT untuk mendapatkan citra ber-watermark.

### Tahap ekstraksi

1. Ambil koefisien DC dari citra (yang mungkin sudah diserang), lalu terapkan DWT dan SVD pada subband LL.
2. Hitung selisih nilai singular terhadap host asli:

   ```
   Sr = (Sw − Sll) / k
   ```

3. Bentuk ulang watermark dengan `Um · diag(Sr) · Vm`, lalu binerkan.

Skema ini bersifat **non-blind**: ekstraksi membutuhkan data dari host asli (`Sll`) dan watermark asli (`Um`, `Vm`).

## Serangan yang diuji

| Serangan | Parameter |
|---|---|
| Salt & pepper noise | kerapatan 0.01 |
| Gaussian noise | mean 0, varians 0.005 |
| Kompresi JPEG | kualitas 25 |
| Median filter | 3×3 |
| Unsharp filter | alpha 0.2 |
| Blur (disk) | radius 3 |
| Crop | dua blok putih 128×128 |

Serangan dapat diaktifkan atau dinonaktifkan dengan mengubah kamus `serangan` pada kode.

## Metrik evaluasi

| Metrik | Fungsi |
|---|---|
| **MSE** | Rata-rata kuadrat selisih piksel antara citra asli dan citra yang dibandingkan |
| **PSNR** (dB) | Kualitas citra. Makin tinggi, makin mirip dengan aslinya |
| **NCC** | Kemiripan watermark hasil ekstraksi dengan watermark asli |
| **CC** | Korelasi Pearson (`corr2` di MATLAB) antara watermark asli dan hasil ekstraksi |

## Hasil

> Isi tabel ini dengan hasil dari citra dan watermark yang Anda pakai (jalankan skrip, salin dari output terminal).

| Serangan | PSNR (dB) | NCC | CC |
|---|---|---|---|
| Tanpa serangan| 42.9660 | 1.0000 | 1.0000 |
| Salt & pepper | 25.3557 | 0.9889 | 0.9505 |
| Gaussian noise| 23.0208 | 1.0000 | 0.9093 |
| JPEG Q=25     | 30.4560 | 1.0000 | 0.9956 |
| Median filter | 28.4773 | 1.0000 | 1.0000 |
| Unsharp filter| 19.8972 | 0.9453 | 0.6882 |
| Blur disk     | 25.9083 | 0.9900 | 0.9505 |
| Crop          | 14.1895 | 0.9854 | 0.8727 |

Tambahkan juga tangkapan layar dari jendela grafik hasil (citra asli, hasil watermark, dan watermark hasil ekstraksi) di folder `images/` lalu tautkan di sini:

```markdown
![Hasil](images/hasil.png)
```

## Struktur proyek

```
.
├── watermark_embed_attack.py   # skrip utama
├── rumah.jpg                   # citra host (contoh)
├── dn2.bmp                     # watermark (contoh)
├── requirements.txt
├── watermarked_image.bmp       # dihasilkan skrip
└── hasil_serangan/             # dihasilkan skrip (citra diserang dan watermark hasil ekstraksi)
```

## Cara menjalankan

Disarankan memakai Python **3.12 atau 3.13** (versi stabil). Pustaka seperti NumPy dan OpenCV belum tentu mendukung versi Python pra-rilis.

```bash
# 1. (opsional) buat lingkungan virtual
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 2. pasang dependensi
pip install -r requirements.txt

# 3. letakkan rumah.jpg dan dn2.bmp di folder yang sama dengan skrip, lalu jalankan
python watermark_embed_attack.py
```

## Parameter yang dapat diubah

| Parameter | Lokasi | Keterangan |
|---|---|---|
| `k` | bagian atas skrip | Faktor kekuatan penyisipan. Makin besar, watermark makin tahan tetapi kualitas citra turun (PSNR turun) |
| `rumah.jpg` | langkah 1 | Citra host |
| `dn2.bmp` | langkah 4 | Citra watermark. Otomatis diperkecil ke ukuran subband LL dan dibinerkan |
| `serangan` | langkah 6 | Daftar serangan yang diuji |

## Catatan teknis

- Gambar otomatis dipotong ke ukuran kelipatan 8 agar pas dengan blok 8×8.
- Watermark disimpan dan dibandingkan dalam bentuk BMP (tanpa kompresi) agar tidak rusak saat penyimpanan.
- Beberapa perbedaan kecil dengan MATLAB: filter `disk` memakai cakram biner, tepi median filter memakai replikasi piksel, dan serangan acak memakai seed tetap agar hasil dapat diulang.
- Karena bersifat non-blind, skema ini tidak cocok untuk kasus yang tidak menyimpan data host.
- Serangan geometris seperti rotasi belum diuji.

## Teknologi

Python · OpenCV · NumPy · PyWavelets · Matplotlib

## Lisensi

Tentukan lisensi yang Anda inginkan (misalnya MIT) dan tambahkan berkas `LICENSE`.

## Penulis

Adli Azhar Arrasyid · [GitHub](https://github.com/Adlys)
