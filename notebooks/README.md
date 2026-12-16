# Notebook Eksplorasi, Pendamping BAB II–IV, & Evaluasi

Folder `notebooks/` berisi 3 notebook Jupyter untuk eksplorasi dataset BISINDO, reproduksi analisis BAB II–III, serta pemeriksaan ulang evaluasi & simulasi aplikasi BAB IV:

1. **[`IsyaratKu_EDA_dan_Pemodelan.ipynb`](IsyaratKu_EDA_dan_Pemodelan.ipynb)** — Audit ekstraksi (`11.470` → `9.085`), distribusi `train`/`val` & 1 vs 2 tangan, komposisi prefix berkas, proyeksi PCA 2D & 50-D, perbandingan model, confusion matrix, dan uji gambar mentah.
2. **[`IsyaratKu_Pendamping_BAB_II_III.ipynb`](IsyaratKu_Pendamping_BAB_II_III.ipynb)** — Gambar `2.1–2.3` (citra latih, landmark 21 titik, audit deteksi) serta sel BAB III (pengolahan koordinat 129-D, pelatihan ulang 3 model dengan parameter terpilih, hitungan kombinasi grid `GridSearchCV`, varians PCA 40-D, dan kesamaan centroid antar-split).
3. **[`IsyaratKu_Evaluasi_BAB_IV.ipynb`](IsyaratKu_Evaluasi_BAB_IV.ipynb)** — Pemeriksaan ulang metrik `metrics_summary.json`, jumlah prediksi benar/salah per model, evaluasi per kelas `A–Z`, serta simulasi komponen aplikasi (`BisindoPredictor.predict_all`, `PredictionSmoother`, dan `WordBuilder`).

## Prasyarat Menjalankan Notebook
1. Aktifkan virtual environment `.venv` berbasis **Python 3.11** (kernel **`Python 3.11 (IsyaratKu .venv)`**). Sel pertama tiap notebook memvalidasi bahwa interpreter aktif berada di dalam `.venv`.
2. Pastikan artefak berikut sudah tersedia (sudah termasuk di repositori):
   - `data/processed/bisindo_landmarks.csv`
   - `data/processed/extraction_audit.json`
   - `models/metrics_summary.json` dan file model `.joblib` (`svm_bisindo.joblib`, `rf_bisindo.joblib`, `knn_bisindo.joblib`)
