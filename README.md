# IsyaratKu — Pengenalan Alfabet Bahasa Isyarat BISINDO Real-Time

Sistem pengenalan alfabet Bahasa Isyarat Indonesia (**BISINDO**, huruf **A–Z**) secara *real-time* berbasis **landmark tangan** menggunakan **Support Vector Machine (SVM)** sebagai model utama, serta **Random Forest** dan **k-Nearest Neighbors (kNN)** sebagai model pembanding.

Proyek ini disusun untuk memenuhi **Tugas Besar (UAS) IF25-31020 Pembelajaran Mesin** (Program Studi Teknik Informatika, FTI ITERA).

---

## Tim Pengembang
- **Kamu (Project Lead)** — ML Modeling, Eksperimen & Evaluasi (SVM, Random Forest, kNN)
- **Awi** — Data Engineering, Ekstraksi Landmark (MediaPipe) & Analisis Dataset
- **Bimas** — Application Engineering, Inferensi Real-Time & UI/UX (`Streamlit`)

---

## Sumber Dataset
- **Nama:** Indonesian Sign Language (BISINDO) — Kaggle
- **Tautan / ID:** `agungmrf/indonesian-sign-language-bisindo` (diunduh otomatis via `kagglehub`)
- **Deskripsi:** `11.470` citra gestur tangan dalam 26 kelas alfabet BISINDO (`A–Z`) yang sudah terbagi menjadi split resmi `images/train` (`9.169` citra) dan `images/val` (`2.301` citra).

---

## Struktur Direktori
```text
BISINDO/
├── app/
│   └── main.py                  # Aplikasi Web Streamlit (Live Translator + Dashboard Evaluasi)
├── data/
│   ├── raw/                     # Opsional folder citra lokal (atau otomatis via --kaggle)
│   └── processed/               # Hasil ekstraksi bisindo_landmarks.csv & audit JSON
├── models/                      # Model terlatih (.joblib) & ringkasan metrik
├── notebooks/
│   ├── IsyaratKu_EDA_dan_Pemodelan.ipynb  # Notebook EDA, proyeksi PCA, & uji prediksi
│   └── README.md                          # Panduan menjalankan notebook
├── reports/
│   └── figures/                 # Grafik evaluasi, confusion matrix, & proyeksi PCA
├── src/
│   ├── config.py                # Konfigurasi path, dimensi fitur (129), & ID dataset Kaggle
│   ├── landmark_extractor.py    # Ekstraksi MediaPipe (2 tangan) & normalisasi koordinat
│   ├── build_dataset.py         # Konversi citra mentah -> CSV landmark + laporan audit
│   ├── train_evaluate.py        # Pelatihan, GridSearchCV, evaluasi & ekspor model
│   └── inference.py             # Prediksi real-time, smoothing frame, & Word Builder
├── tests/
│   └── test_pipeline.py         # Unit test normalisasi landmark & pipeline ML
├── PLAN.md                      # Rencana kerja detail, arsitektur, & pembagian tugas
└── requirements.txt
```

---

## Panduan Setup & Menjalankan Proyek

> **Catatan Kompatibilitas:** Gunakan **Python 3.11** (direkomendasikan untuk kompatibilitas `mediapipe`).

### 1. Buat Virtual Environment & Install Dependensi
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Siapkan Dataset & Ekstraksi Landmark Tangan (Awi)
Dataset Kaggle `agungmrf/indonesian-sign-language-bisindo` dapat diunduh sekaligus diekstrak secara otomatis menggunakan `kagglehub`:
```powershell
python -m src.build_dataset --kaggle --output-csv data/processed/bisindo_landmarks.csv
```
Atau arahkan manual ke folder citra lokal dengan `--input-dir <path_ke_folder_images>`. Struktur `images/train/<Huruf>/*.jpg`, `images/val/<Huruf>/*.jpg`, `<Partisipan>/<Huruf>/*.jpg`, maupun `<Huruf>/*.jpg` semuanya didukung otomatis.

Hasil ekstraksi Kaggle yang tersimpan di `data/processed/bisindo_landmarks.csv` mencakup **9.085** dari **11.470** citra (`79,21%` detection rate; `7.252` `train` dan `1.833` `val`). Rincian skema dan audit tersedia di `data/processed/README.md`, sedangkan eksplorasi visualnya dapat dilihat di `notebooks/IsyaratKu_EDA_dan_Pemodelan.ipynb`.

### 3. Pelatihan & Evaluasi Model (Kamu)
```powershell
python -m src.train_evaluate --dataset data/processed/bisindo_landmarks.csv
```
Perintah ini menjalankan `GridSearchCV` untuk **SVM**, **Random Forest**, dan **kNN**, menyimpan model terbaik ke `models/`, ringkasan metrik ke `models/metrics_summary.json`, dan grafik evaluasi ke `reports/figures/`.

### 4. Jalankan Aplikasi Real-Time IsyaratKu (Bimas)
```powershell
streamlit run app/main.py
```

### 5. Jalankan Pengujian Unit
```powershell
pytest -v
```
