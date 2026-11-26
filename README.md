# 🧠 Klasifikasi Tumor Otak dari Citra MRI (Machine Learning Klasik)

Proyek ini memprediksi apakah sebuah citra MRI otak berlabel **tumor** atau **non-tumor** menggunakan fitur statistik/tekstur (first-order dan GLCM) dari file CSV dataset, ditambah fitur yang dihitung ulang dari citra.

> Proyek **bukan** alat diagnosis klinis.

## Data

- 3.762 citra MRI + `Brain Tumor.csv` (fitur first-order, GLCM, dan kolom `Class`).
- **Sumber:** Mata Kuliah Machine Learning
- **Label** berasal dari CSV bawaan dataset dan **tidak diverifikasi oleh ahli radiologi**.
- Dataset tidak disertakan di repo ini.

## Metodologi

1. Pemeriksaan kualitas data, pembuangan 63 duplikat (3.762 → 3.699 baris), pembuangan fitur konstan
2. Ekstraksi fitur dari citra dengan _alignment_ berdasarkan nama file (bukan urutan folder) + validasi terhadap baseline acak
3. EDA: distribusi kelas, korelasi, daya pisah tiap fitur, pemeriksaan visual label
4. Split _stratified_ 80/20, `Pipeline` (imputer → scaler → model), perbandingan 5 model dengan 5-fold CV
5. Ablation fitur (first-order / GLCM / CSV / citra / gabungan) dan pemeriksaan kebocoran (CV acak vs CV blok nomor gambar)
6. Hyperparameter tuning (`GridSearchCV`), evaluasi tunggal di test set
7. Permutation importance dan analisis false negative

## Hasil (test set, 740 citra)

| Metrik                   | Nilai                                     |
| ------------------------ | ----------------------------------------- |
| Model                    | SVM (RBF), C = 10, gamma = 0,01           |
| ROC-AUC                  | 0,9996 (CV: 0,9996)                       |
| Akurasi (threshold 0,5)  | 99,05%                                    |
| Precision / recall tumor | 0,997 / 0,982 (6 false negative dari 334) |

![Confusion matrix dan ROC](images/confusion_roc.png)

## Temuan utama

- Daya pisah terutama berasal dari **fitur tekstur GLCM**: satu fitur (Entropy/Energy/ASM) saja menghasilkan ROC-AUC ≈ 0,99.
- SVM, Hist Gradient Boosting, bahkan regresi logistik berperforma **setara secara statistik**.
- Fitur hasil hitung ulang dari citra menurunkan kesalahan dari 1,62% menjadi 0,81% (CV).
- Lonjakan dari 87% pada versi awal terutama karena **scaling dan pembersihan data**, bukan model yang lebih rumit.
- Penyesuaian threshold untuk memaksimalkan recall **tidak memperbaiki** hasil di test (tumor yang terlewat diprediksi dengan keyakinan salah).

## Keterbatasan

- Kedua kelas tampak berbeda dalam **penampilan umum citra** (level irisan, masking, kontras). Model mungkin sebagian mengenali _gaya citra_, bukan tumor. Belum diuji pada data eksternal.
- Tidak ada ID pasien, sehingga kebocoran tingkat pasien tidak dapat dikesampingkan.
- Fitur adalah ringkasan statistik per citra, bukan pola spasial.

## Cara menjalankan

```bash
pip install -r requirements.txt
```

Susun data seperti berikut, lalu jalankan `Brain_Tumor_Classification.ipynb`:

```
data/Brain Tumor.csv
data/Brain Tumor/Brain Tumor/Image1.jpg ...
```

Path dapat diubah di sel konfigurasi (`DATA_DIR`, `IMAGE_DIR`).
