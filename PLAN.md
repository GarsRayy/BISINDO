# Perencanaan Tugas Besar — IsyaratKu (IF25-31020 Pembelajaran Mesin)

## 1. Informasi Proyek
- **Judul:** IsyaratKu: Sistem Pengenalan Alfabet Bahasa Isyarat BISINDO Real-Time Berbasis Landmark Tangan Menggunakan Support Vector Machine
- **Sumber Dataset:** Indonesian Sign Language (BISINDO) — Kaggle (`agungmrf/indonesian-sign-language-bisindo`, `11.470` citra dalam split `train` & `val`, 26 kelas A–Z)
- **Model Utama:** Support Vector Machine (SVM)
- **Model Pembanding:** Random Forest & k-Nearest Neighbors (kNN)
- **Deadline Pengumpulan:** **16 Desember 2026** (Laporan PDF + Video YouTube maks. 15 menit)
- **Bobot Penilaian UAS:** Video YouTube (**30%**), Laporan PDF (**20%**), Tanya Jawab 15 menit (**50%**)

---

## 2. Desain Arsitektur Sistem

### 2.1 Representasi Fitur (129 Dimensi, 2 Tangan + Relasi Inter-Tangan)
Karena alfabet BISINDO menggunakan gestur **1 tangan maupun 2 tangan**, `MediaPipe Hands` dijalankan dengan `max_num_hands=2`:
- Setiap tangan memiliki 21 titik $(x, y, z)$ = **63 fitur**, ditambah **3 fitur jarak relatif** antar-*wrist* $(dx, dy, dz)$ saat 2 tangan terdeteksi (total **129 fitur**).
- Koordinat tangan tunggal di-*mirror* ke ruang kanonik kanan, sedangkan 2 tangan diurutkan deterministik (tangan kiri di slot 0, tangan kanan di slot 1). Jika hanya 1 tangan terdeteksi, 66 fitur slot kedua & inter-tangan diisi `0.0`.
- **Normalisasi (*Translation & Scale Invariance*):**
  - Koordinat tiap tangan digeser relatif terhadap *wrist* (titik 0): $p'_i = p_i - p_0$.
  - Diskalakan oleh norma maksimum koordinat relatif tangan: $\hat{p}_i = p'_i / \max(\|p'_j\|_2, \epsilon)$.

### 2.2 Pipeline Eksperimen & Validasi
- **Validasi Terpisah (`kaggle_predefined_split`):** Menggunakan pembagian resmi Kaggle (`images/train` vs `images/val`) dengan `StratifiedKFold(n_splits=5)` pada `train`, serta fallback *Group-Independent Split* (`GroupKFold`) jika dataset memiliki kolom multi-partisipan.
- **Pipeline Model:**
  - `SVM`: `StandardScaler` + `SVC(probability=True)` (`GridSearchCV` pada `kernel`, `C`, `gamma`, `class_weight`).
  - `Random Forest`: `RandomForestClassifier` (`GridSearchCV` pada `n_estimators`, `max_depth`, `min_samples_split`, `class_weight`).
  - `kNN`: opsional `StandardScaler` + `KNeighborsClassifier` (`GridSearchCV` pada `n_neighbors`, `weights`, `metric`).
- **Eksperimen Reduksi Dimensi (Materi 07):** Evaluasi tambahan `PCA(40)` pada fitur 129-D + SVM.
- **Metrik Evaluasi:** `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1-Score`, `Weighted F1-Score`, `ROC-AUC (OvR)`, `Confusion Matrix`, dan **Latensi Inferensi (ms/sampel)**.

### 2.3 Aplikasi Web (`Streamlit` + `OpenCV`)
- Menggunakan modul **`src/landmark_extractor.py`** yang sama persis dengan fase training.
- Fitur aplikasi:
  1. **Live Translator:** Deteksi webcam real-time + overlay skeleton tangan + *Prediction Smoothing* (*moving window* + *confidence threshold*) + **Word Builder** (Spasi, Hapus, Clear).
  2. **Uji Gambar Statis:** Upload gambar tangan untuk pengujian cepat tanpa webcam.
  3. **Dashboard Evaluasi & Dataset:** Menampilkan metrik SVM vs RF vs kNN, *Confusion Matrix*, distribusi kelas A–Z, dan proyeksi PCA 2D.

---

## 3. Pembagian Kerja Tim

| Anggota | Peran | Tugas Teknis | Bagian Laporan PDF & Video |
| :--- | :--- | :--- | :--- |
| **Kamu** | Project Lead & ML Modeling | Setup Git, `train_evaluate.py`, eksperimen *Group vs Stratified*, `GridSearchCV` (SVM, RF, kNN), analisis metrik & latensi | Penjelasan Metode & Model (20%), Skema Eksperimen (20%), Hasil Model (10%) |
| **Awi** | Data Engineer & Feature Extraction | Download & audit dataset Mendeley, `landmark_extractor.py`, `build_dataset.py`, audit *detection failure*, visualisasi PCA | Pemahaman Dataset (10%), *Data Preparation & Feature Engineering* |
| **Bimas** | Application Engineer & UI/UX | `inference.py` (*smoothing* & *Word Builder*), `app/main.py` (Streamlit), pengujian real-time lintas partisipan | Latar Belakang (5%), Definisi Masalah (5%), Tahapan Penggunaan Model (15%), Simulasi Aplikasi (15%) |

---

## 4. Alur Git & Jadwal Kerja (7 – 16 Desember 2026)

### Branching Strategy
- `main`: kode stabil siap demo/UAS.
- `dev`: integrasi harian.
- `feat/data-awi`, `feat/model-lead`, `feat/app-bimas`: branch pengembangan masing-masing anggota.

### Jadwal 9 Hari
1. **Hari 1 (7 Des):** Setup repo, install `.venv` (Python 3.11), download dataset Mendeley ke `data/raw/`.
2. **Hari 2 (8 Des):** Ekstraksi landmark (`build_dataset.py`), hasilkan `bisindo_landmarks.csv` & audit dataset; buat kerangka UI.
3. **Hari 3–4 (9–10 Des):** Eksperimen & tuning SVM, RF, kNN (`train_evaluate.py`), hasilkan `.joblib` dan grafik evaluasi.
4. **Hari 5–6 (11–12 Des):** Integrasi model ke `app/main.py`, uji real-time oleh Kamu, Awi, dan Bimas di pencahayaan berbeda.
5. **Hari 7 (13 Des):** *Code freeze*, susun draf Laporan PDF lengkap sesuai 8 komponen rubrik Materi 12.
6. **Hari 8 (14 Des):** Finalisasi Laporan PDF, rekam & edit Video YouTube (≤ 15 menit).
7. **Hari 9 (15–16 Des):** Upload YouTube & kumpulkan Laporan PDF sebelum tenggat **16 Desember**, dilanjutkan simulasi Tanya Jawab UAS bertiga.
