"""Streamlit web application for IsyaratKu real-time BISINDO recognition."""

from __future__ import annotations

import html
import json
import os
import random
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

CHALLENGE_WORDS = ["HALO", "ITERA", "KODE", "SAINS", "BISINDO", "BELAJAR", "SUKSES", "KARYA"]


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .isyarat-hero {
            background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%);
            padding: 1.35rem 1.7rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.1rem;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .isyarat-hero h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .isyarat-hero p {
            margin: 0.3rem 0 0.75rem 0;
            font-size: 0.95rem;
            color: rgba(255, 255, 255, 0.90);
        }
        .hero-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .hero-tag {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.25);
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #ffffff;
        }
        .hero-tag-accent {
            background: #f59e0b;
            border-color: #f59e0b;
            color: #1f2937;
        }
        .letter-tile {
            border-radius: 14px;
            padding: 1rem 1.1rem;
            text-align: center;
            margin-bottom: 0.75rem;
        }
        .letter-tile-active {
            background: #0d9488;
            color: #ffffff;
        }
        .letter-tile-idle {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            color: #0f172a;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .letter-kicker {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            opacity: 0.85;
        }
        .letter-big {
            font-size: 3.2rem;
            font-weight: 800;
            line-height: 1.08;
            margin: 0.2rem 0;
        }
        .letter-meta {
            font-size: 0.84rem;
            font-weight: 500;
            opacity: 0.9;
        }
        .word-board {
            border: 1px solid #99f6e4;
            border-left: 4px solid #0d9488;
            background: #ffffff;
            color: #0f172a;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            min-height: 3.1rem;
            margin-bottom: 0.75rem;
            word-break: break-word;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .camera-standby {
            border: 1.5px dashed #5eead4;
            border-radius: 16px;
            padding: 3.2rem 1.5rem;
            text-align: center;
            background: #ffffff;
            color: #0f172a;
        }
        .camera-standby h3 {
            margin: 0.6rem 0 0.35rem 0;
            font-size: 1.15rem;
            font-weight: 700;
            color: #0f172a;
        }
        .camera-standby p {
            margin: 0 auto;
            max-width: 28rem;
            font-size: 0.9rem;
            color: #475569;
        }
        .challenge-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.38rem;
            align-items: center;
            margin: 0.45rem 0 0.65rem 0;
        }
        .char-chip {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 2.1rem;
            height: 2.3rem;
            border-radius: 8px;
            font-weight: 800;
            font-size: 1rem;
        }
        .char-done {
            background: #0d9488;
            color: #ffffff;
        }
        .char-next {
            background: #fef3c7;
            border: 2px solid #f59e0b;
            color: #92400e;
        }
        .char-todo {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: #64748b;
        }
        .podium-card {
            border-radius: 14px;
            padding: 1rem 1.1rem;
            border: 1px solid #e2e8f0;
            background: #ffffff;
            color: #0f172a;
            margin-bottom: 0.9rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .podium-card-top {
            border-color: #5eead4;
            background: #f0fdfa;
        }
        .compare-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.55rem;
            margin-bottom: 0.65rem;
        }
        .compare-card {
            border-radius: 12px;
            padding: 0.75rem 0.6rem;
            text-align: center;
            border: 1px solid #e2e8f0;
            background: #ffffff;
            color: #0f172a;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .compare-card-primary {
            border: 1.5px solid #0d9488;
            background: #f0fdfa;
        }
        .compare-model {
            font-size: 0.72rem;
            font-weight: 700;
            color: #475569;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .compare-card-primary .compare-model {
            color: #0f766e;
        }
        .compare-letter {
            font-size: 2.15rem;
            font-weight: 800;
            line-height: 1.1;
            margin: 0.25rem 0 0.2rem 0;
            color: #0f172a;
        }
        .compare-card-primary .compare-letter-active {
            color: #0d9488;
        }
        .compare-meta {
            font-size: 0.72rem;
            color: #64748b;
            font-weight: 600;
        }
        .consensus-pill {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .consensus-agree {
            background: #ccfbf1;
            color: #0f766e;
        }
        .consensus-split {
            background: #fef3c7;
            color: #92400e;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    if "word_builder" not in st.session_state:
        st.session_state.word_builder = WordBuilder(hold_seconds=1.2)
    if "run_camera" not in st.session_state:
        st.session_state.run_camera = False
    if "challenge_word" not in st.session_state:
        st.session_state.challenge_word = CHALLENGE_WORDS[0]
    if "challenge_score" not in st.session_state:
        st.session_state.challenge_score = 0
    if "last_celebrated_word" not in st.session_state:
        st.session_state.last_celebrated_word = ""
    if "challenge_enabled" not in st.session_state:
        st.session_state.challenge_enabled = True


def _matched_prefix_len(typed_text: str, target_word: str) -> int:
    clean = typed_text.strip().upper().split(" ")[-1] if typed_text.strip() else ""
    if not clean:
        return 0
    for idx in range(min(len(clean), len(target_word)), 0, -1):
        if clean.endswith(target_word[:idx]):
            return idx
    return 0


def _pick_next_challenge_word() -> None:
    choices = [w for w in CHALLENGE_WORDS if w != st.session_state.challenge_word]
    st.session_state.challenge_word = random.choice(choices) if choices else CHALLENGE_WORDS[0]
    st.session_state.last_celebrated_word = ""
    st.session_state.word_builder.clear()


def _render_challenge_bar() -> None:
    target = st.session_state.challenge_word
    typed = st.session_state.word_builder.text
    matched = _matched_prefix_len(typed, target)
    completed = target in typed.upper().replace(" ", "") or matched == len(target)

    if completed and st.session_state.last_celebrated_word != target:
        st.session_state.challenge_score += 1
        st.session_state.last_celebrated_word = target
        st.balloons()

    chips = []
    for i, ch in enumerate(target):
        if completed or i < matched:
            cls = "char-chip char-done"
        elif i == matched:
            cls = "char-chip char-next"
        else:
            cls = "char-chip char-todo"
        chips.append(f'<span class="{cls}">{html.escape(ch)}</span>')

    st.markdown(
        f"**Tantangan Eja Kata** &nbsp;·&nbsp; Skor: **{st.session_state.challenge_score}**"
        f'<div class="challenge-strip">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )
    if completed:
        st.success(f"Kata **{target}** selesai dieja. Klik **Kata Baru** untuk tantangan berikutnya.")


def _build_compare_cards_html(
    predictions: dict[str, tuple[str, float, list[tuple[str, float]], float]] | None,
    available_models: list[str],
    primary_model: str,
) -> str:
    cards: list[str] = []
    short_names = {
        "SVM (Utama)": "SVM (Utama)",
        "Random Forest": "Random Forest",
        "kNN": "kNN",
    }
    voted_labels: list[str] = []
    for name in available_models:
        is_primary = name == primary_model
        card_cls = "compare-card compare-card-primary" if is_primary else "compare-card"
        display = html.escape(short_names.get(name, name))
        if predictions and name in predictions:
            lbl, conf, _, lat_ms = predictions[name]
            voted_labels.append(lbl)
            letter_cls = "compare-letter compare-letter-active" if is_primary else "compare-letter"
            letter_html = html.escape(lbl)
            meta_html = f"{conf * 100:.1f}% · {lat_ms:.2f} ms"
        else:
            letter_cls = "compare-letter"
            letter_html = "—"
            meta_html = "Menunggu"
        cards.append(
            f'<div class="{card_cls}">'
            f'<div class="compare-model">{display}</div>'
            f'<div class="{letter_cls}">{letter_html}</div>'
            f'<div class="compare-meta">{meta_html}</div>'
            f"</div>"
        )

    cols = max(1, len(available_models))
    grid_html = (
        f'<div class="compare-grid" style="grid-template-columns: repeat({cols}, minmax(0, 1fr));">'
        f'{"".join(cards)}</div>'
    )

    if voted_labels:
        unique_votes = set(voted_labels)
        if len(unique_votes) == 1:
            consensus_html = (
                f'<div class="consensus-pill consensus-agree">'
                f"{len(voted_labels)}/{len(voted_labels)} model sepakat: {html.escape(voted_labels[0])}"
                f"</div>"
            )
        else:
            consensus_html = '<div class="consensus-pill consensus-split">Prediksi antar model berbeda</div>'
        return grid_html + consensus_html

    return grid_html


def _render_prediction_panel(
    pred_slot: st.delta_generator.DeltaGenerator,
    predictions: dict[str, tuple[str, float, list[tuple[str, float]], float]] | None,
    available_models: list[str],
    primary_model: str,
    stable_label: str | None,
    hold_progress: float,
    text_output: str,
) -> None:
    with pred_slot.container():
        st.markdown("**Perbandingan Prediksi Real-Time (3 Model)**")
        st.markdown(
            _build_compare_cards_html(predictions, available_models, primary_model),
            unsafe_allow_html=True,
        )

        st.caption(f"Huruf Stabil ({primary_model}): **{stable_label or '—'}**")
        st.progress(hold_progress, text="Tahan gestur untuk mengunci huruf")

        top3 = predictions[primary_model][2] if predictions and primary_model in predictions else []
        if top3:
            st.markdown(f"**Top-3 Kandidat ({primary_model})**")
            for rank, (cand, prob) in enumerate(top3, 1):
                st.progress(min(max(float(prob), 0.0), 1.0), text=f"#{rank}  {cand} — {prob * 100:.1f}%")

        st.markdown("**Papan Kata**")
        display_text = html.escape(text_output) if text_output else "Belum ada huruf"
        cursor = "_" if st.session_state.run_camera else ""
        st.markdown(f'<div class="word-board">{display_text}{cursor}</div>', unsafe_allow_html=True)

        if st.session_state.challenge_enabled:
            _render_challenge_bar()


def _probe_available_cameras(max_index: int = 3) -> list[int]:
    """Return camera indices that open and deliver a valid frame."""
    found: list[int] = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(idx)
        cap.release()
    return found


def _render_static_image_prediction(
    image_bytes: bytes,
    predictor: BisindoPredictor,
    available: list[str],
    primary_model: str,
    key_prefix: str,
) -> None:
    """Decode an uploaded or browser-captured image and render 3-model predictions."""
    raw_bytes = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return

    with HandLandmarkExtractor(static_image_mode=True) as extractor:
        features, annotated, num_hands = extractor.extract_from_bgr(img_bgr, draw=True)
    col_img, col_res = st.columns([1.2, 1])
    col_img.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
    if features is None:
        col_res.error("Tangan tidak terdeteksi pada gambar. Gunakan foto dengan posisi tangan lebih jelas.")
        return

    all_preds = predictor.predict_all(features)
    lbl, _, top3, _ = all_preds[primary_model]
    col_res.markdown(f"**Hasil Perbandingan 3 Model ({num_hands} Tangan)**")
    col_res.markdown(
        _build_compare_cards_html(all_preds, available, primary_model),
        unsafe_allow_html=True,
    )
    for rank, (cand, prob) in enumerate(top3, 1):
        col_res.progress(min(max(float(prob), 0.0), 1.0), text=f"#{rank}  {cand} — {prob * 100:.1f}%")
    if col_res.button(
        f"Tambahkan '{lbl}' ke Papan Kata",
        key=f"add_{key_prefix}",
        icon=":material/add:",
        type="primary",
        width="stretch",
    ):
        st.session_state.word_builder.text += lbl
        st.rerun()


def _render_live_tab(predictor: BisindoPredictor) -> None:
    available = predictor.available_models()
    if not available:
        st.warning(
            "Belum ada model terlatih di folder `models/`. "
            "Jalankan `python -m src.build_dataset --kaggle` lalu `python -m src.train_evaluate` terlebih dahulu."
        )
        return

    with st.sidebar:
        st.subheader(":material/sign_language: Studio IsyaratKu")
        st.metric("Skor Tantangan", f"{st.session_state.challenge_score} kata")
        st.divider()
        st.caption("PENGATURAN INFERENSI")
        primary_model = st.selectbox("Model Utama (Papan Kata)", available, index=0)
        st.caption("SVM, Random Forest, dan kNN memprediksi bersamaan di layar utama.")
        min_conf = st.slider("Ambang Confidence", 0.1, 0.95, 0.55, 0.05)
        window_size = st.slider("Jendela Smoothing (frame)", 3, 25, 10, 1)
        hold_secs = st.slider("Durasi Tahan Huruf (detik)", 0.5, 3.0, 1.2, 0.1)
        cam_options = st.session_state.get("detected_cameras") or [0, 1, 2]
        cam_index = st.selectbox(
            "Sumber Kamera",
            cam_options,
            index=0,
            format_func=lambda idx: f"Kamera {idx} ({'Utama / Laptop' if idx == 0 else 'Eksternal / Virtual'})",
        )
        if st.button("Cek Kamera Aktif", width="stretch"):
            st.session_state.run_camera = False
            detected = _probe_available_cameras(3)
            if detected:
                st.session_state.detected_cameras = detected
                st.success(f"Kamera aktif ditemukan: {detected}")
                st.rerun()
            else:
                st.warning("Tidak ada kamera bebas. Pastikan OBS sudah melepas kamera.")
        mirror_cam = st.checkbox("Mirror Kamera", value=True)
        st.session_state.challenge_enabled = st.checkbox(
            "Mode Tantangan Eja Kata", value=st.session_state.challenge_enabled
        )

    st.session_state.word_builder.hold_seconds = hold_secs

    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns(6)
    if ctrl1.button("Mulai", icon=":material/videocam:", type="primary", width="stretch"):
        st.session_state.run_camera = True
    if ctrl2.button("Stop", icon=":material/stop_circle:", width="stretch"):
        st.session_state.run_camera = False
    if ctrl3.button("Spasi", icon=":material/space_bar:", width="stretch"):
        st.session_state.word_builder.add_space()
    if ctrl4.button("Hapus", icon=":material/backspace:", width="stretch"):
        st.session_state.word_builder.backspace()
    if ctrl5.button("Reset", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.word_builder.clear()
    if ctrl6.button("Kata Baru", icon=":material/shuffle:", width="stretch"):
        _pick_next_challenge_word()

    video_col, info_col = st.columns([3, 2])
    frame_slot = video_col.empty()
    pred_slot = info_col.empty()

    if st.session_state.run_camera:
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            st.error(
                f"Tidak dapat mengakses webcam (index {cam_index}). "
                "Pastikan kamera tidak sedang dipakai aplikasi lain (mis. OBS) atau coba pilih Kamera lain di sidebar."
            )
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
                            all_preds = predictor.predict_all(features)
                            label, conf, _, _ = all_preds[primary_model]
                            stable = smoother.update(label, conf)
                            _, progress = st.session_state.word_builder.update(stable)
                        else:
                            all_preds, stable, progress = None, None, 0.0

                        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frame_slot.image(frame_rgb, channels="RGB", width="stretch")
                        _render_prediction_panel(
                            pred_slot,
                            all_preds,
                            available,
                            primary_model,
                            stable,
                            progress,
                            st.session_state.word_builder.text,
                        )
                        time.sleep(0.01)
                finally:
                    cap.release()
    else:
        frame_slot.markdown(
            """
            <div class="camera-standby">
                <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#0d9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M23 7l-7 5 7 5V7z"></path>
                    <rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>
                </svg>
                <h3>Kamera Siap Digunakan</h3>
                <p>Tekan <b>Mulai</b> untuk melihat prediksi SVM, Random Forest, dan kNN sekaligus secara real-time, atau uji foto di bawah.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_prediction_panel(
            pred_slot,
            None,
            available,
            primary_model,
            None,
            0.0,
            st.session_state.word_builder.text,
        )

    with st.expander("Tips Penggunaan", icon=":material/tips_and_updates:"):
        st.markdown(
            "- Pastikan pencahayaan cukup terang dan posisi tangan utuh di dalam frame.\n"
            "- Untuk huruf 2 tangan (`A`, `B`, `D`, `G`, `H`, `K`, `M`, `N`, `P`, `Q`, `S`, `T`, `W`, `X`), tampilkan kedua tangan sejajar di depan kamera.\n"
            "- Tahan gestur sekitar **1,2 detik** hingga indikator penuh untuk menambahkan huruf ke Papan Kata."
        )

    st.divider()
    st.subheader("Uji Cepat: Upload Gambar & Kamera Browser")
    up_col, cam_col = st.columns(2)
    with up_col:
        uploaded = st.file_uploader("Upload citra gestur tangan (.jpg / .png)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            _render_static_image_prediction(uploaded.read(), predictor, available, primary_model, "upload")

    with cam_col:
        if st.toggle("Aktifkan Kamera Browser (untuk Link Cloud / HP)", value=False):
            snapshot = st.camera_input("Ambil foto gestur tangan lewat browser")
            if snapshot is not None:
                _render_static_image_prediction(snapshot.read(), predictor, available, primary_model, "browser_cam")
        else:
            st.info(
                "Aktifkan toggle di atas jika aplikasi diakses lewat link online (Streamlit Cloud / HP) "
                "agar bisa langsung memotret lewat kamera browser."
            )


def _render_evaluation_tab() -> None:
    if not DEFAULT_METRICS_JSON.exists():
        st.info("Belum ada hasil evaluasi (`models/metrics_summary.json`). Jalankan `train_evaluate.py`.")
        return

    summary = json.loads(DEFAULT_METRICS_JSON.read_text(encoding="utf-8"))
    st.markdown(
        f"**Strategi Split:** `{summary['split_strategy']}` &nbsp;|&nbsp; "
        f"**CV:** `{summary['cv_strategy']}` &nbsp;|&nbsp; "
        f"**Train / Test:** `{summary['train_samples']}` / `{summary['test_samples']}` sampel"
    )

    sorted_models = sorted(
        summary["models"].values(),
        key=lambda item: item["test_metrics"]["accuracy"],
        reverse=True,
    )
    podium_cols = st.columns(len(sorted_models))
    for idx, (col, info) in enumerate(zip(podium_cols, sorted_models)):
        tm = info["test_metrics"]
        card_cls = "podium-card podium-card-top" if idx == 0 else "podium-card"
        score_color = "#0d9488" if idx == 0 else "inherit"
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div style="font-size: 0.78rem; font-weight: 700; text-transform: uppercase; opacity: 0.7;">Peringkat #{idx + 1}</div>
                    <div style="font-size: 1rem; font-weight: 700; margin-top: 0.1rem;">{html.escape(info['display_name'])}</div>
                    <div style="font-size: 1.75rem; font-weight: 800; color: {score_color}; margin: 0.2rem 0;">{tm['accuracy'] * 100:.2f}%</div>
                    <div style="font-size: 0.85rem; opacity: 0.82;">
                        Macro F1: <b>{tm['macro_f1'] * 100:.2f}%</b> &nbsp;·&nbsp; {tm['inference_ms_per_sample']:.3f} ms
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    is_kaggle_split = summary.get("split_strategy") == "kaggle_predefined_split"
    rows = []
    for info in summary["models"].values():
        tm = info["test_metrics"]
        sh = info.get("stratified_holdout_metrics", {})
        ov = info.get("original_val_metrics") or {}
        if is_kaggle_split:
            rows.append(
                {
                    "Model": info["display_name"],
                    "Val Acc": tm["accuracy"],
                    "Val Macro F1": tm["macro_f1"],
                    "Original-Val Acc": ov.get("accuracy"),
                    "Original-Val F1": ov.get("macro_f1"),
                    "Stratified CV F1": info["cv_macro_f1"],
                    "ROC-AUC (OvR)": tm.get("roc_auc_ovr_macro"),
                    "Latensi (ms/sampel)": tm["inference_ms_per_sample"],
                }
            )
        else:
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
            f"**Eksperimen PCA (Materi 07):** Reduksi `129-D -> {pca_exp['n_components']}-D` "
            f"(Cumulative Explained Variance **{pca_exp['explained_variance_ratio_sum'] * 100:.1f}%**) "
            f"mencapai Test Acc **{pm['accuracy']:.4f}**, Macro F1 **{pm['macro_f1']:.4f}**, "
            f"latensi **{pm['inference_ms_per_sample']:.4f} ms/sampel**."
        )

    fig_col1, fig_col2 = st.columns(2)
    for col, (fig_name, caption) in zip(
        [fig_col1, fig_col2],
        [
            ("model_comparison.png", "Perbandingan Performa SVM vs Random Forest vs kNN"),
            ("confusion_matrix_svm.png", "Confusion Matrix Model Utama (SVM)"),
        ],
    ):
        fig_path = FIGURES_DIR / fig_name
        if fig_path.exists():
            col.image(str(fig_path), caption=caption, width="stretch")


def _render_dataset_tab() -> None:
    if DEFAULT_AUDIT_JSON.exists():
        audit = json.loads(DEFAULT_AUDIT_JSON.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Citra", f"{audit['total_images']:,}")
        c2.metric("Berhasil Ekstrak", f"{audit['detected_images']:,}")
        c3.metric("Detection Rate", f"{audit['detection_rate'] * 100:.1f}%")
        split_label = "Split" if audit.get("per_source_kind_counts") else "Partisipan"
        c4.metric(f"Jumlah {split_label}", audit["num_participants"])

        if audit["per_label_counts"]:
            st.markdown("**Distribusi Sampel per Huruf (A–Z)**")
            st.bar_chart(pd.Series(audit["per_label_counts"], name="Jumlah Sampel"))
    else:
        st.info("Belum ada audit ekstraksi (`data/processed/extraction_audit.json`).")

    pca_fig = FIGURES_DIR / "pca_2d_projection.png"
    if pca_fig.exists():
        st.image(str(pca_fig), caption="Proyeksi PCA 2D Ruang Fitur Landmark (129-D)", width="stretch")

    if DEFAULT_DATASET_CSV.exists():
        df_head = pd.read_csv(DEFAULT_DATASET_CSV, nrows=10)
        st.markdown("**Preview Dataset Landmark (`bisindo_landmarks.csv`)**")
        st.dataframe(df_head.iloc[:, :10], width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="IsyaratKu — BISINDO Studio",
        page_icon=":material/sign_language:",
        layout="wide",
    )
    _inject_custom_css()
    _init_session_state()

    svm_badge = "SVM Utama"
    if DEFAULT_METRICS_JSON.exists():
        try:
            summary_data = json.loads(DEFAULT_METRICS_JSON.read_text(encoding="utf-8"))
            svm_acc = summary_data.get("models", {}).get("svm", {}).get("test_metrics", {}).get("accuracy")
            if isinstance(svm_acc, (int, float)):
                svm_badge = f"SVM Utama · {svm_acc * 100:.2f}% Akurasi"
        except Exception:
            pass

    st.markdown(
        f"""
        <div class="isyarat-hero">
            <h1>IsyaratKu</h1>
            <p>Pengenalan alfabet Bahasa Isyarat BISINDO (A–Z) real-time berbasis landmark tangan.</p>
            <div class="hero-tags">
                <span class="hero-tag">{svm_badge}</span>
                <span class="hero-tag">Komparasi 3 Model Live</span>
                <span class="hero-tag hero-tag-accent">Tantangan Eja Kata</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    predictor = BisindoPredictor()
    tab1, tab2, tab3 = st.tabs(
        [
            ":material/sign_language: Live Translator",
            ":material/analytics: Evaluasi Model",
            ":material/dataset: Dataset & Fitur",
        ]
    )
    with tab1:
        _render_live_tab(predictor)
    with tab2:
        _render_evaluation_tab()
    with tab3:
        _render_dataset_tab()


if __name__ == "__main__":
    main()
