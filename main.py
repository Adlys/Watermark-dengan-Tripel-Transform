import os
import cv2
import numpy as np
import pywt
import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
HASIL = os.path.join(FOLDER, "hasil_serangan")
os.makedirs(HASIL, exist_ok=True)

k = 30  # faktor kekuatan penyisipan
np.random.seed(0)


# ============================================================
# FUNGSI BANTU
# ============================================================
def hitung_mse_psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else float("inf")
    return mse, psnr


def hitung_ncc(rec, asli):
    """Sama dengan MATLAB: sum(sum(rec.*asli)) / sum(sum(rec.*rec))"""
    pembagi = np.sum(rec * rec)
    return np.sum(rec * asli) / pembagi if pembagi > 0 else 0.0


def hitung_cc(rec, asli):
    """Sama dengan corr2 di MATLAB (korelasi Pearson)."""
    if rec.std() == 0 or asli.std() == 0:
        return 0.0
    return np.corrcoef(rec.ravel(), asli.ravel())[0, 1]


def matriks_dc(citra, baris, kolom):
    c = np.float32(citra)
    dc = np.zeros((baris, kolom))
    for i in range(baris):
        for j in range(kolom):
            dc[i, j] = cv2.dct(c[i*8:(i+1)*8, j*8:(j+1)*8])[0, 0]
    return dc


def ekstrak_watermark(citra):
    """Padanan blok [Extrack] di MATLAB."""
    dc2 = matriks_dc(citra, baris, kolom)
    LLw, _ = pywt.dwt2(dc2, 'db1')
    Sw = np.linalg.svd(LLw, compute_uv=False)
    Sr = (Sw - Sll) / k                      # Sr = (Sw - Sc) / k
    pesan = Um @ np.diag(Sr) @ Vm            # message2 = Um*Sr*Vm'
    return (pesan > 0.5).astype(np.float64)  # im2bw


# ============================================================
# FUNGSI SERANGAN (padanan kode MATLAB)
# ============================================================
def atk_salt_pepper(a, kerapatan=0.01):
    out = a.copy()
    r = np.random.rand(*out.shape)
    out[r < kerapatan / 2] = 0
    out[r > 1 - kerapatan / 2] = 255
    return out


def atk_gaussian(a, mean=0.0, var=0.005):
    # imnoise MATLAB bekerja pada skala 0-1, jadi sigma dikali 255
    noise = np.random.normal(mean, np.sqrt(var), a.shape) * 255
    return np.uint8(np.clip(a + noise, 0, 255))


def atk_jpeg(a, kualitas=25):
    _, enc = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, kualitas])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)


def atk_median(a):
    return cv2.medianBlur(a, 3)


def atk_unsharp(a, alpha=0.2):
    h = np.array([[-alpha, alpha - 1, -alpha],
                  [alpha - 1, alpha + 5, alpha - 1],
                  [-alpha, alpha - 1, -alpha]]) / (alpha + 1)
    return cv2.filter2D(a, -1, h, borderType=cv2.BORDER_CONSTANT)


def atk_blur_disk(a, r=3):
    y, x = np.ogrid[-r:r+1, -r:r+1]
    h = (x**2 + y**2 <= r**2).astype(np.float64)
    h /= h.sum()
    return cv2.filter2D(a, -1, h, borderType=cv2.BORDER_REPLICATE)


def atk_crop(a):
    out = a.copy()
    out[99:227, 99:227] = 255
    out[299:427, 299:427] = 255
    return out


# ============================================================
# 1. BACA GAMBAR HOST
# ============================================================
img = cv2.imread(os.path.join(FOLDER, "rumah.jpg"))
if img is None:
    raise SystemExit("rumah.jpg tidak ditemukan di folder script")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
m, n = gray.shape
m, n = (m // 8) * 8, (n // 8) * 8
gray = gray[:m, :n]
C = np.float32(gray)
baris, kolom = m // 8, n // 8

# ============================================================
# 2-3. DCT -> DWT -> SVD (host)
# ============================================================
matrikDC = matriks_dc(C, baris, kolom)
LL, (LH, HL, HH) = pywt.dwt2(matrikDC, 'db1')
Ull, Sll, Vll = np.linalg.svd(LL, full_matrices=False)

# ============================================================
# 4. WATERMARK
# ============================================================
wm = cv2.imread(os.path.join(FOLDER, "dn2.bmp"), cv2.IMREAD_GRAYSCALE)
if wm is None:
    raise SystemExit("dn2.bmp tidak ditemukan di folder script")
wm = cv2.resize(wm, (LL.shape[1], LL.shape[0]), interpolation=cv2.INTER_NEAREST)
_, wm = cv2.threshold(wm, 127, 1, cv2.THRESH_BINARY)
ms = wm.astype(np.float64)
Um, Sm, Vm = np.linalg.svd(ms, full_matrices=False)

# ============================================================
# 5. EMBEDDING
# ============================================================
Se = Sll + k * Sm
LLm = Ull @ np.diag(Se) @ Vll
matrikDCM = pywt.idwt2((LLm, (LH, HL, HH)), 'db1')[:baris, :kolom]

watermarked = np.zeros_like(C)
for i in range(baris):
    for j in range(kolom):
        dct_blok = cv2.dct(C[i*8:(i+1)*8, j*8:(j+1)*8])
        dct_blok[0, 0] = matrikDCM[i, j]
        watermarked[i*8:(i+1)*8, j*8:(j+1)*8] = cv2.idct(dct_blok)

watermarked = np.uint8(np.clip(np.round(watermarked), 0, 255))
cv2.imwrite(os.path.join(FOLDER, "watermarked_image.bmp"), watermarked)

mse0, psnr0 = hitung_mse_psnr(gray, watermarked)
print(f"Setelah penyisipan -> MSE: {mse0:.4f} | PSNR: {psnr0:.4f} dB")

# ============================================================
# 6. SERANGAN (aktifkan/nonaktifkan dengan menghapus baris)
# ============================================================
serangan = {
    "Tanpa serangan":        watermarked.copy(),
    "Salt & pepper 0.01":    atk_salt_pepper(watermarked, 0.01),
    "Gaussian var 0.005":    atk_gaussian(watermarked, 0, 0.005),
    "JPEG Q=25":             atk_jpeg(watermarked, 25),
    "Median filter":         atk_median(watermarked),
    "Unsharp filter":        atk_unsharp(watermarked),
    "Blur disk r=3":         atk_blur_disk(watermarked, 3),
}
if m >= 427 and n >= 427:
    serangan["Crop (2 blok putih)"] = atk_crop(watermarked)
else:
    print("Catatan: serangan crop dilewati (gambar lebih kecil dari 427x427)")

# ============================================================
# 7. EKSTRAKSI + UKUR
# ============================================================
hasil = []
print("\n{:<22}{:>10}{:>11}{:>9}{:>9}".format("Serangan", "MSE", "PSNR (dB)", "NCC", "CC"))
print("-" * 61)
for nama, att in serangan.items():
    mse, psnr = hitung_mse_psnr(gray, att)
    rec = ekstrak_watermark(att)
    ncc = hitung_ncc(rec, ms)
    cc = hitung_cc(rec, ms)
    hasil.append((nama, att, rec, psnr, ncc, cc))
    print("{:<22}{:>10.4f}{:>11.4f}{:>9.4f}{:>9.4f}".format(nama, mse, psnr, ncc, cc))

    kode = nama.replace(" ", "_").replace("&", "dan").replace("=", "").replace(".", "")
    cv2.imwrite(os.path.join(HASIL, f"diserang_{kode}.bmp"), att)
    cv2.imwrite(os.path.join(HASIL, f"recover_{kode}.bmp"), np.uint8(rec * 255))

# ============================================================
# 8. TAMPILKAN
# ============================================================
# Figur 1: tahapan DCT-DWT-SVD dan hasil penyisipan
fig1, axs = plt.subplots(3, 4, figsize=(16, 11))
axs[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axs[0, 0].set_title("Asli (warna)")
axs[0, 1].imshow(gray, cmap="gray"); axs[0, 1].set_title("Grayscale")
axs[0, 2].imshow(matrikDC, cmap="gray"); axs[0, 2].set_title(f"matrikDC {matrikDC.shape[1]}x{matrikDC.shape[0]}")
axs[0, 3].imshow(LL, cmap="gray"); axs[0, 3].set_title(f"LL {LL.shape[1]}x{LL.shape[0]}")
axs[1, 0].imshow(LH, cmap="gray"); axs[1, 0].set_title("LH")
axs[1, 1].imshow(HL, cmap="gray"); axs[1, 1].set_title("HL")
axs[1, 2].imshow(HH, cmap="gray"); axs[1, 2].set_title("HH")
axs[1, 3].plot(Sll); axs[1, 3].set_title("Nilai Singular LL")
axs[2, 0].imshow(wm, cmap="gray"); axs[2, 0].set_title("Watermark (biner)")
axs[2, 1].imshow(watermarked, cmap="gray"); axs[2, 1].set_title(f"Watermarked (PSNR {psnr0:.1f} dB)")
axs[2, 2].imshow(cv2.absdiff(gray, watermarked), cmap="gray"); axs[2, 2].set_title("Selisih (asli vs watermarked)")
for ax in axs.flat:
    if ax is not axs[1, 3]:
        ax.axis("off")
plt.tight_layout()

# Figur 2: hasil serangan (atas: gambar diserang, bawah: watermark hasil ekstraksi)
jml = len(hasil)
fig2, axs2 = plt.subplots(2, jml, figsize=(2.8 * jml, 6))
for idx, (nama, att, rec, psnr, ncc, cc) in enumerate(hasil):
    axs2[0, idx].imshow(att, cmap="gray")
    axs2[0, idx].set_title(f"{nama}\nPSNR {psnr:.1f} dB", fontsize=8)
    axs2[1, idx].imshow(rec, cmap="gray")
    axs2[1, idx].set_title(f"Recover\nNCC {ncc:.3f} | CC {cc:.3f}", fontsize=8)
    axs2[0, idx].axis("off")
    axs2[1, idx].axis("off")
plt.tight_layout()
plt.show()