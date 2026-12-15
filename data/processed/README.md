# Processed Landmark Dataset (`bisindo_landmarks.csv`)

Folder ini menyimpan hasil ekstraksi fitur landmark tangan **129 dimensi** dari dataset Kaggle Indonesian Sign Language (`agungmrf/indonesian-sign-language-bisindo`) yang dihasilkan oleh `python -m src.build_dataset --kaggle`.

## Ringkasan Audit Ekstraksi (`extraction_audit.json`)
- **Total citra diproses:** `11.470`
- **Berhasil terdeteksi (`detected_images`):** `9.085` (`79,21%`)
- **Gagal deteksi (`failed_images`):** `2.385`
- **Jumlah kelas:** `26` (`A–Z`)
- **Distribusi split (`participant`):** `train` = `7.252`, `val` = `1.833`
- **Distribusi sumber (`source_kind`):** `original` = `7.433`, `augmented` = `1.652`

## Skema Kolom CSV (`134` kolom)
| Kolom | Tipe | Deskripsi |
| :--- | :--- | :--- |
| `participant` | `str` | Split asal Kaggle (`train` / `val`) atau ID partisipan |
| `label` | `str` | Kelas huruf alfabet BISINDO (`A–Z`) |
| `source_kind` | `str` | Sumber citra (`original` atau `augmented` berdasarkan prefix filename) |
| `filename` | `str` | Path relatif citra terhadap root dataset |
| `num_hands` | `int` | Jumlah tangan aktif terdeteksi (`1` atau `2`) |
| `f0..f62` | `float` | 21 titik `(x, y, z)` tangan pertama ternormalisasi (canonically mirrored jika 1 tangan kiri) |
| `f63..f125` | `float` | 21 titik `(x, y, z)` tangan kedua ternormalisasi (`0.0` jika hanya 1 tangan) |
| `f126..f128` | `float` | Offset relatif antar-*wrist* `(dx, dy, dz)` ternormalisasi oleh skala rata-rata |
