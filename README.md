# Klasifikasi Gambar Cuaca — CNN vs Vision Transformer

Proyek klasifikasi gambar cuaca menjadi 4 kelas: **Cloudy, Rain, Shine, Sunrise**.
Model utama adalah CNN `Sequential` yang menggabungkan **transfer learning
(MobileNetV2)** dengan layer **`Conv2D` + `MaxPooling2D` eksplisit** (memenuhi
Kriteria 4); sebagai pembanding dilatih juga sebuah **Vision Transformer (ViT)**.
Model CNN diekspor ke **SavedModel, TF-Lite, dan TFJS**. Seluruh pipeline berjalan
di dalam Docker.

## Dataset
[Multi-class Weather Dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset)
(Kaggle, `pratik2901/multiclass-weather-dataset`). Dipilih karena tidak dipakai di
kelas, memiliki 4 kelas, dan **resolusi gambar tidak seragam** (tanpa preprocessing
resolusi). Dibagi **70% train / 15% validation / 15% test** (stratified per kelas,
via `split-folders`), sehingga test set benar-benar held-out.

## Arsitektur CNN (model yang dinilai)
`Sequential` (urut dari atas):
`Rescaling([0,1]→[-1,1])` → **MobileNetV2** (pra-latih ImageNet, dibekukan) →
**`Conv2D(128, 3×3, relu)`** → **`MaxPooling2D(2×2)`** → `GlobalAveragePooling2D` →
`Dense(64)+Dropout(0.3)` → `Dense(4, softmax)`.

Kriteria **Sequential + Conv2D + Pooling** terpenuhi **secara eksplisit** di tingkat
atas model: notebook mencetak layer tingkat-atas → `Conv2D eksplisit: 1`,
`Pooling eksplisit: 2` (MaxPooling2D + GlobalAveragePooling2D), selain 52 Conv2D di
dalam basis MobileNetV2. Optimizer Adam, loss `categorical_crossentropy`. Augmentasi
(rotasi/shift/zoom/flip) **hanya** pada data train. Callbacks: `EarlyStopping`,
`ModelCheckpoint`, `ReduceLROnPlateau`.

**Kenapa transfer learning?** CNN dari nol pada 786 gambar training terbukti tidak
stabil — validasi 3-seed memberi test **68.8% ± 19.4%** (dua dari tiga seed gagal
<85%); hasilnya bergantung pada keberuntungan inisialisasi. MobileNetV2 + kepala
Conv2D/Pooling ini menghilangkan lotere tersebut: 3-seed **92.25% ± 0.73%** (semua ≥91%).

## Vision Transformer (pembanding, tidak dinilai / tidak diekspor)
ViT ringkas dibangun dari layer Keras (`MultiHeadAttention`, patch 16×16, 4 blok
transformer), dilatih **dari nol**. Pada seed 42 test 88.95%, di bawah CNN (93.02%);
rata-rata 3-seed juga di bawah CNN (ViT ~87% vs CNN ~92%), konsisten dengan
ekspektasi ViT pada dataset kecil. ViT tidak diekspor ke format submission.

## Model Performance
Model CNN (MobileNetV2, yang dinilai), split held-out test (seed 42):

| Metric | CNN (dinilai) | ViT (pembanding) |
|---|---|---|
| Train accuracy | **99.11%** | — |
| Val accuracy | 95.21% | — |
| **Test accuracy** | **93.02%** | 88.95% |
| Test loss | 0.2206 | 0.3288 |

- Memenuhi Kriteria 5 (train & test ≥85%); train juga ≥95% (bonus).
- 95% CI akurasi test: **±3.81%** → [89.22%, 96.83%] (n_test=172); |val−test| = 2.19% (stabil).
- **Stabilitas 3-seed** (varians split+init): CNN **92.25% ± 0.73%** (min 91.28%, semua ≥85%),
  jauh lebih andal daripada CNN dari nol (68.8% ± 19.4%). ViT juga stabil (~87%).

## Menjalankan (Docker)
`kaggle.json` **tidak** disertakan. Sediakan kredensial via variabel lingkungan.

```bash
# 1. Build image
docker build -t weather-cnn .

# 2. Jalankan notebook end-to-end (download data, training, evaluasi, ekspor model).
#    Notebook dieksekusi in-place; output tersimpan di notebook.ipynb.
docker run --rm \
  -e KAGGLE_USERNAME=<username> -e KAGGLE_KEY=<key> \
  -v "$PWD":/work \
  weather-cnn
```

Setelah selesai, folder `submission/` berisi `saved_model/`, `tflite/`,
`tfjs_model/`, dan `notebook.ipynb` yang sudah ada output-nya.

## Verifikasi Legitimasi Skor (tanpa k-fold)
Kriteria 3 mewajibkan split train/val/test tetap, jadi k-fold tidak dipakai.
Sebagai gantinya legitimasi dijaga lewat: test set held-out (dievaluasi sekali),
split terstratifikasi tanpa kebocoran, augmentasi hanya di train, laporan
per-kelas (`classification_report` + confusion matrix), kesepakatan **val ≈ test**,
dan **95% CI** akurasi test `1.96·√(p(1−p)/n)`.

## Reproducibility (Seed)
Semua sumber acak dikunci dengan `SEED = 42` agar hasil dapat direproduksi:
- `random.seed`, `np.random.seed`, `tf.random.set_seed` → inisialisasi bobot & shuffle.
- `splitfolders.ratio(..., seed=SEED)` → pembagian train/val/test yang sama tiap run.
- `flow_from_directory(..., seed=SEED)` → urutan augmentasi train yang konsisten.

Catatan: seed mengunci split dan inisialisasi, tetapi operasi TensorFlow di CPU
tidak 100% deterministik, sehingga akurasi masih bisa bervariasi beberapa persen
antar-run (lihat catatan variansi ViT di Future Work).

## Struktur
```
submission/
├─ notebook.ipynb     # sudah dijalankan, ada output (CNN + perbandingan ViT)
├─ Dockerfile
├─ README.md
├─ requirements.txt
├─ saved_model/       # CNN — saved_model.pb + variables/
├─ tflite/            # CNN — model.tflite + label.txt
└─ tfjs_model/        # CNN — model.json + *.bin
```

## Future Work
- **Skala data & regime yang tepat.** Uji ulang di dataset besar (>10k gambar,
  banyak kelas — mis. Tiny-ImageNet) untuk mengejar bonus akurasi test ≥95% dan
  agar perbandingan model punya daya statistik yang cukup.
- **Verifikasi ViT small-data ([arXiv:2112.13492](https://arxiv.org/abs/2112.13492), SPT+LSA).**
  Pada dataset ini hasilnya *inconclusive*: vanilla ViT 84.9% vs SPT+LSA 83.1%
  (Δ−1.7%), tetapi test set hanya 172 gambar → 95% CI ±5.3%, dan variansi antar-run
  vanilla saja 84.9–88.4%. Efek klaim (~3%) lebih kecil dari noise. Tindak lanjut:
  jalankan **3–5 seed per varian** (mean±std) dan uji di regime paper agar
  kesimpulan sahih.
- **Latih di GPU (Colab T4/TPU).** CPU membatasi ukuran model/dataset; GPU
  memungkinkan input lebih besar, ViT lebih dalam, dan epoch lebih banyak.
- **Fine-tuning MobileNetV2.** Basis kini dibekukan; membuka sebagian layer atas
  (LR kecil) berpotensi menaikkan akurasi mendekati bonus ≥95% test.
- **Inferensi lintas platform** end-to-end: uji TFJS di browser dan TF-Lite di
  perangkat mobile, bukan hanya TF-Lite di notebook.
- **Robustify data**: tambah data untuk kelas minoritas, uji augmentasi lain
  (brightness/contrast) dan k-fold hanya bila dataset diperkecil untuk estimasi
  variansi.

## Teknologi
Python, TensorFlow/Keras, TensorFlow Lite, TensorFlow.js, NumPy, Matplotlib,
Seaborn, scikit-learn, Pillow, split-folders, Docker.
