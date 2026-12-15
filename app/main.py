"""Streamlit web application for IsyaratKu real-time BISINDO recognition."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_AUDIT_JSON, DEFAULT_DATASET_CSV, DEFAULT_METRICS_JSON, FIGURES_DIR
from src.inference import BisindoPredictor, PredictionSmoother, WordBuilder
from src.landmark_extractor import HandLandmarkExtractor


def _init_session_state() -> None:
    if "word_builder" not in st.session_state:
        st.session_state.word_builder = WordBuilder(hold_seconds=1.2)
    if "run_camera" not in st.session_state:
        st.session_state.run_camera = False


def _render_prediction_panel(
    pred_slot: st.delta_generator.DeltaGenerator,
    label: str | None,
    confidence: float,
    top3: list[tuple[str, float]],
    latency_ms: float,
    stable_label: str | None,
    hold_progress: float,
    text_output: str,
) -> None:
    with pred_slot.container():
        st.subheader("Hasil Prediksi")
        col_a, col_b = st.columns(2)
        col_a.metric("Huruf Terdeteksi", label or "-")
        col_b.metric("Confidence", f"{confidence * 100:.1f}%" if label else "-")
        st.caption(f"Huruf Stabil: **{stable_label or '-'}** | Latensi: **{latency_ms:.2f} ms**")
        st.progress(hold_progress, text="Tahan gestur untuk menambahkan huruf ke kalimat")

        if top3:
            st.markdown("**Top-3 Kandidat:**")
            for cand, prob in top3:
                st.write(f"- **{cand}**: {prob * 100:.1f}%")

        st.markdown("### Perangkai Kata (*Word Builder*)")
        st.code(text_output or "(kosong)", language=None)


def _render_live_tab(predictor: BisindoPredictor) -> None:
    available = predictor.available_models()
    if not available:
        st.warning(
            "Belum ada model terlatih di folder `models/`. "
            "Jalankan `python -m src.build_dataset` lalu `python -m src.train_evaluate` terlebih dahulu."
        )
        return

    with st.sidebar:
        st.header("Pengaturan Inferensi")
        selected_model = st.selectbox("Pilih Model", available, index=0)
        min_conf = st.slider("Ambang Confidence", 0.1, 0.95, 0.55, 0.05)
        window_size = st.slider("Jendela Smoothing (frame)", 3, 25, 10, 1)
        hold_secs = st.slider("Durasi Tahan Huruf (detik)", 0.5, 3.0, 1.2, 0.1)
        mirror_cam = st.checkbox("Mirror Kamera", value=True)

    st.session_state.word_builder.hold_seconds = hold_secs

    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns(5)
    if ctrl1.button("Mulai Kamera", type="primary", width="stretch"):
        st.session_state.run_camera = True
    if ctrl2.button("Hentikan", width="stretch"):
        st.session_state.run_camera = False
    if ctrl3.button("Spasi", width="stretch"):
        st.session_state.word_builder.add_space()
    if ctrl4.button("Hapus", width="stretch"):
        st.session_state.word_builder.backspace()
    if ctrl5.button("Reset Teks", width="stretch"):
        st.session_state.word_builder.clear()

    video_col, info_col = st.columns([3, 2])
    frame_slot = video_col.empty()
    pred_slot = info_col.empty()

    if st.session_state.run_camera:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Tidak dapat mengakses webcam (index 0).")
            st.session_state.run_camera = False
        else:
            smoother = PredictionSmoother(window_size=window_size, min_confidence=min_conf)
            with HandLandmarkExtractor(static_image_mode=False) as extractor:
                try:
                    while st.session_state.run_camera:
                        ok, frame = cap.read()
                        if not ok:
                            st.error("Gagal membaca frame dari webcam.")
                            break
                        if mirror_cam:
                            frame = cv2.flip(frame, 1)

                        features, annotated, _ = extractor.extract_from_bgr(frame, draw=True)
                        if features is not None:
                            label, conf, top3, lat_ms = predictor.predict(features, selected_model)
                            stable = smoother.update(label, conf)
                            _, progress = st.session_state.word_builder.update(stable)
                        else:
                            label, conf, top3, lat_ms, stable, progress = None, 0.0, [], 0.0, None, 0.0

                        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frame_slot.image(frame_rgb, channels="RGB", width="stretch")
                        _render_prediction_panel(
                            pred_slot,
                            label,
                            conf,
                            top3,
                            lat_ms,
                            stable,
                            progress,
                            st.session_state.word_builder.text,
                        )
                        time.sleep(0.01)
                finally:
                    cap.release()
    else:
        _render_prediction_panel(
            pred_slot,
            None,
            0.0,
            [],
            0.0,
            None,
            0.0,
            st.session_state.word_builder.text,
        )

    st.divider()
    st.subheader("Uji Cepat dengan Upload Gambar")
    uploaded = st.file_uploader("Upload citra gestur tangan (.jpg / .png)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        raw_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            with HandLandmarkExtractor(static_image_mode=True) as extractor:
                features, annotated, num_hands = extractor.extract_from_bgr(img_bgr, draw=True)
            col_img, col_res = st.columns(2)
            col_img.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
            if features is None:
                col_res.error("Tangan tidak terdeteksi pada gambar.")
            else:
                lbl, conf, top3, lat_ms = predictor.predict(features, selected_model)
                col_res.metric("Prediksi Huruf", lbl)
                col_res.metric("Confidence", f"{conf * 100:.1f}%")
                col_res.write(f"Tangan terdeteksi: **{num_hands}** | Latensi: **{lat_ms:.2f} ms**")
                for cand, prob in top3:
                    col_res.write(f"- {cand}: {prob * 100:.1f}%")


def _render_evaluation_tab() -> None:
    if not DEFAULT_METRICS_JSON.exists():
        st.info("Belum ada hasil evaluasi (`models/metrics_summary.json`). Jalankan `train_evaluate.py`.")
        return

    summary = json.loads(DEFAULT_METRICS_JSON.read_text(encoding="utf-8"))
    st.markdown(
        f"**Strategi Split:** `{summary['split_strategy']}` | "
        f"**CV:** `{summary['cv_strategy']}` | "
        f"**Train / Test:** {summary['train_samples']} / {summary['test_samples']} sampel"
    )

    rows = []
    for info in summary["models"].values():
        tm = info["test_metrics"]
        sh = info.get("stratified_holdout_metrics", {})
        rows.append(
            {
                "Model": info["display_name"],
                "Subject-Independent Acc": tm["accuracy"],
                "Subject-Independent F1": tm["macro_f1"],
                "Stratified 80/20 Acc": sh.get("accuracy"),
                "Stratified 80/20 F1": sh.get("macro_f1"),
                "GroupKFold CV F1": info["cv_macro_f1"],
                "ROC-AUC (OvR)": tm.get("roc_auc_ovr_macro"),
                "Latensi (ms/sampel)": tm["inference_ms_per_sample"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch")

    pca_exp = summary.get("pca_experiment")
    if pca_exp:
        pm = pca_exp["test_metrics"]
        st.info(
            f"**Eksperimen PCA (Materi 07):** Reduksi 129-D → {pca_exp['n_components']}-D "
            f"(Cumulative Explained Variance **{pca_exp['explained_variance_ratio_sum'] * 100:.1f}%**) "
            f"mencapai Subject-Independent Acc **{pm['accuracy']:.4f}**, Macro F1 **{pm['macro_f1']:.4f}**, "
            f"latensi **{pm['inference_ms_per_sample']:.4f} ms/sampel**."
        )

    for fig_name, caption in [
        ("model_comparison.png", "Perbandingan Performa SVM vs Random Forest vs kNN"),
        ("confusion_matrix_svm.png", "Confusion Matrix Model Utama (SVM)"),
    ]:
        fig_path = FIGURES_DIR / fig_name
        if fig_path.exists():
            st.image(str(fig_path), caption=caption, width="stretch")


def _render_dataset_tab() -> None:
    if DEFAULT_AUDIT_JSON.exists():
        audit = json.loads(DEFAULT_AUDIT_JSON.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Citra", audit["total_images"])
        c2.metric("Berhasil Ekstrak", audit["detected_images"])
        c3.metric("Detection Rate", f"{audit['detection_rate'] * 100:.1f}%")
        c4.metric("Jumlah Partisipan", audit["num_participants"])

        if audit["per_label_counts"]:
            st.bar_chart(pd.Series(audit["per_label_counts"], name="Jumlah Sampel"))
    else:
        st.info("Belum ada audit ekstraksi (`data/processed/extraction_audit.json`).")

    pca_fig = FIGURES_DIR / "pca_2d_projection.png"
    if pca_fig.exists():
        st.image(str(pca_fig), caption="Proyeksi PCA 2D Ruang Fitur Landmark (129-D)", width="stretch")

    if DEFAULT_DATASET_CSV.exists():
        df_head = pd.read_csv(DEFAULT_DATASET_CSV, nrows=10)
        st.markdown("**Preview Dataset Landmark (`bisindo_landmarks.csv`):**")
        st.dataframe(df_head.iloc[:, :10], width="stretch")


def main() -> None:
    st.set_page_config(page_title="IsyaratKu — BISINDO Real-Time", layout="wide")
    _init_session_state()

    st.title("IsyaratKu: Pengenalan Alfabet BISINDO Real-Time")
    st.caption(
        "Berbasis Landmark Tangan MediaPipe (129-D) & Support Vector Machine (Pembanding: Random Forest, kNN)"
    )

    predictor = BisindoPredictor()
    tab1, tab2, tab3 = st.tabs(["Live Translator", "Evaluasi Model", "Dataset & Fitur"])
    with tab1:
        _render_live_tab(predictor)
    with tab2:
        _render_evaluation_tab()
    with tab3:
        _render_dataset_tab()


if __name__ == "__main__":
    main()
