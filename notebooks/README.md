# Notebook Eksplorasi & Evaluasi (`IsyaratKu_EDA_dan_Pemodelan.ipynb`)

Folder ini berisi notebook Jupyter [IsyaratKu_EDA_dan_Pemodelan.ipynb](IsyaratKu_EDA_dan_Pemodelan.ipynb) untuk analisis eksploratif dataset landmark BISINDO, proyeksi PCA, perbandingan model, serta uji prediksi gambar mentah.

## Prasyarat Menjalankan Notebook
1. Aktifkan virtual environment `.venv` berbasis **Python 3.11** (kernel `IsyaratKu .venv`). Sel pertama notebook memvalidasi bahwa interpreter aktif berada di dalam `.venv`.
2. Pastikan artefak berikut sudah tersedia (sudah termasuk di repositori):
   - `data/processed/bisindo_landmarks.csv`
   - `data/processed/extraction_audit.json`
   - `models/metrics_summary.json` dan file model `.joblib` (`svm_bisindo.joblib`, `rf_bisindo.joblib`, `knn_bisindo.joblib`)

## Ringkasan Isi Notebook
1. **Audit Ekstraksi & EDA**: Distribusi `train` vs `val` per kelas (`A–Z`), proporsi gestur 1 tangan vs 2 tangan, serta komposisi prefix file (`original` vs `augmented`).
2. **Proyeksi PCA**: Kurva *cumulative explained variance* hingga 50 komponen dan visualisasi proyeksi PCA 2D untuk 26 kelas.
3. **Evaluasi Model**: Perbandingan metrik validasi (`Accuracy`, `Macro Precision/Recall/F1`, `ROC-AUC`, dan latensi inferensi) antara SVM, Random Forest, dan kNN serta *confusion matrix* SVM.
4. **Uji Citra Mentah**: Pengujian *end-to-end* langsung pada sampel citra validasi Kaggle atau foto pribadi melalui variabel `CUSTOM_IMAGE_PATH`.
