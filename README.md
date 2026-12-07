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
- **Nama:** BISINDO DATASET (Mendeley Data)
- **Tautan:** https://data.mendeley.com/datasets/4xnkvr88tk (`DOI: 10.17632/4xnkvr88tk.1`)
- **Deskripsi:** Citra gestur tangan dari 7 partisipan yang merepresentasikan 26 huruf alfabet BISINDO (A–Z).

---

## Struktur Direktori
```text
BISINDO/
├── app/
│   └── main.py                  # Aplikasi Web Streamlit (Live Translator + Dashboard Evaluasi)
├── data/
│   ├── raw/                     # Letakkan dataset Mendeley di sini (di-ignore oleh Git)
│   └── processed/               # Hasil ekstraksi bisindo_landmarks.csv & audit JSON
├── models/                      # Model terlatih (.joblib) & ringkasan metrik
├── notebooks/                   # Eksplorasi Jupyter (opsional)
├── reports/
│   └── figures/                 # Grafik evaluasi, confusion matrix, & proyeksi PCA
├── src/
│   ├── config.py                # Konfigurasi path, dimensi fitur (126), & hyperparameter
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

### 2. Siapkan Dataset
Unduh dataset dari Mendeley (`4xnkvr88tk`) lalu ekstrak ke folder `data/raw/`.
Struktur yang didukung otomatis oleh `build_dataset.py`:
- `data/raw/<Partisipan>/<Huruf>/*.jpg` *(direkomendasikan untuk Subject-Independent Split)*, atau
- `data/raw/<Huruf>/*.jpg`

### 3. Ekstraksi Landmark Tangan (Awi)
```powershell
python -m src.build_dataset --input-dir data/raw --output-csv data/processed/bisindo_landmarks.csv
```

### 4. Pelatihan & Evaluasi Model (Kamu)
```powershell
python -m src.train_evaluate --dataset data/processed/bisindo_landmarks.csv
```
Perintah ini menjalankan `GridSearchCV` untuk **SVM**, **Random Forest**, dan **kNN**, menyimpan model terbaik ke `models/`, ringkasan metrik ke `models/metrics_summary.json`, dan grafik evaluasi ke `reports/figures/`.

### 5. Jalankan Aplikasi Real-Time IsyaratKu (Bimas)
```powershell
streamlit run app/main.py
```

### 6. Jalankan Pengujian Unit
```powershell
pytest -v
```
