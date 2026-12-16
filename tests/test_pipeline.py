"""Unit and end-to-end smoke tests for the IsyaratKu ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.build_dataset import infer_metadata, infer_source_kind, resolve_input_dir
from src.config import FEATURE_COLUMNS, FEATURE_DIM, HAND_FEATURE_DIM, LANDMARKS_PER_HAND
from src.inference import BisindoPredictor, PredictionSmoother, WordBuilder
from src.landmark_extractor import normalize_single_hand, normalize_two_hand_landmarks
from src.train_evaluate import run_training_pipeline


def _make_hand(offset_x: float = 0.0, scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(7)
    base = rng.uniform(0.1, 0.5, size=(LANDMARKS_PER_HAND, 3)).astype(np.float32)
    base *= scale
    base[:, 0] += offset_x
    return base


def test_normalize_single_hand_translation_and_scale_invariance() -> None:
    hand = _make_hand(offset_x=0.0, scale=1.0)
    shifted_scaled = hand * 2.5 + np.array([[0.4, -0.3, 0.1]], dtype=np.float32)

    norm_a = normalize_single_hand(hand)
    norm_b = normalize_single_hand(shifted_scaled)

    assert norm_a.shape == (HAND_FEATURE_DIM,)
    assert np.allclose(norm_a, norm_b, atol=1e-5)
    assert np.allclose(norm_a[:3], 0.0, atol=1e-6)  # wrist anchored at origin


def test_normalize_two_hand_landmarks_padding_and_ordering() -> None:
    left_hand = _make_hand(offset_x=0.1)
    right_hand = _make_hand(offset_x=0.7)

    one_hand_vec = normalize_two_hand_landmarks([right_hand])
    assert one_hand_vec.shape == (FEATURE_DIM,)
    assert np.allclose(one_hand_vec[HAND_FEATURE_DIM:], 0.0)

    vec_lr = normalize_two_hand_landmarks([left_hand, right_hand])
    vec_rl = normalize_two_hand_landmarks([right_hand, left_hand])
    assert np.allclose(vec_lr, vec_rl, atol=1e-6)
    assert not np.allclose(vec_lr[2 * HAND_FEATURE_DIM :], 0.0)
    assert np.allclose(normalize_two_hand_landmarks([]), 0.0)

    # Default filter_resting=False keeps both hands in the 129-D vector
    active_hand = _make_hand(offset_x=0.3)
    active_hand[:, 1] *= 0.4
    resting_hand = _make_hand(offset_x=0.4)
    resting_hand[:, 1] += 0.65
    unfiltered_vec = normalize_two_hand_landmarks([active_hand, resting_hand], ["Right", "Left"])
    assert not np.allclose(unfiltered_vec[HAND_FEATURE_DIM:], 0.0)

    # Resting hand at bottom of frame should be dropped when filter_resting=True
    filtered_vec = normalize_two_hand_landmarks(
        [active_hand, resting_hand], ["Right", "Left"], filter_resting=True
    )
    assert np.allclose(filtered_vec[HAND_FEATURE_DIM:], 0.0)

    # Left vs Right single hand should mirror x-coordinates into canonical space
    right_vec = normalize_two_hand_landmarks([active_hand], ["Right"])
    mirrored_input = active_hand.copy()
    mirrored_input[:, 0] *= -1.0
    left_vec = normalize_two_hand_landmarks([mirrored_input], ["Left"])
    assert np.allclose(right_vec, left_vec, atol=1e-6)


def test_infer_metadata_layouts(tmp_path: Path) -> None:
    p1 = tmp_path / "participant_1" / "a" / "img_01.jpg"
    assert infer_metadata(p1, tmp_path) == ("participant_1", "A")

    p2 = tmp_path / "b" / "B_0001_AR.jpg"
    assert infer_metadata(p2, tmp_path) == ("group_ar", "B")

    p3 = tmp_path / "a" / "A_0001.jpg"
    assert infer_metadata(p3, tmp_path) == ("group_base", "A")

    p4 = tmp_path / "images" / "train" / "a" / "augmented_image_1.jpg"
    assert infer_metadata(p4, tmp_path) == ("train", "A")

    p5 = tmp_path / "images" / "val" / "b" / "rotate_image_2.jpg"
    assert infer_metadata(p5, tmp_path) == ("val", "B")

    p6 = tmp_path / "images" / "test" / "c" / "10.jpg"
    assert infer_metadata(p6, tmp_path) == ("test", "C")


def test_infer_source_kind() -> None:
    assert infer_source_kind(Path("train/A/augmented_image_1.jpg")) == "augmented"
    assert infer_source_kind(Path("val/B/FLIP_image_2.jpg")) == "augmented"
    assert infer_source_kind(Path("val/C/Rotate_image_3.jpg")) == "augmented"
    assert infer_source_kind(Path("train/A/12.jpg")) == "original"
    assert infer_source_kind(Path("A/A_0001.jpg")) == "original"


def test_resolve_input_dir_local_and_missing(tmp_path: Path) -> None:
    local_dir = tmp_path / "local_bisindo"
    (local_dir / "A").mkdir(parents=True)
    (local_dir / "A" / "sample.jpg").write_bytes(b"fake-jpg")
    assert resolve_input_dir(local_dir, use_kaggle=False) == local_dir

    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        resolve_input_dir(missing_dir, use_kaggle=False)


def test_prediction_smoother_and_word_builder() -> None:
    smoother = PredictionSmoother(window_size=4, min_confidence=0.6)
    assert smoother.update("A", 0.5) is None  # below threshold
    assert smoother.update("A", 0.9) is None  # warming up (1/2)
    assert smoother.update("A", 0.9) == "A"
    assert smoother.update("A", 0.9) == "A"

    wb = WordBuilder(hold_seconds=1.0)
    committed, prog = wb.update("A", now=10.0)
    assert not committed and prog == 0.0
    committed, prog = wb.update("A", now=10.5)
    assert not committed and 0.49 <= prog <= 0.51
    committed, prog = wb.update("A", now=11.1)
    assert committed and prog == 1.0 and wb.text == "A"

    # Holding same gesture does not repeat infinitely
    committed, _ = wb.update("A", now=12.0)
    assert not committed and wb.text == "A"

    wb.add_space()
    wb.update("B", now=13.0)
    wb.update("B", now=14.1)
    assert wb.text == "A B"
    wb.backspace()
    assert wb.text == "A "
    wb.clear()
    assert wb.text == ""


def test_end_to_end_training_and_inference_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    labels = ["A", "B", "C", "D"]
    participants = ["p1", "p2", "p3", "p4"]
    for idx, lbl in enumerate(labels):
        center = np.zeros(FEATURE_DIM, dtype=np.float32)
        center[idx * 5 : idx * 5 + 5] = 2.0
        for p in participants:
            for _ in range(5):
                sample = center + rng.normal(0, 0.25, size=FEATURE_DIM).astype(np.float32)
                row = {"participant": p, "label": lbl}
                for col, val in zip(FEATURE_COLUMNS, sample.tolist()):
                    row[col] = val
                rows.append(row)

    csv_path = tmp_path / "landmarks.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    models_dir = tmp_path / "models"
    figures_dir = tmp_path / "figures"
    metrics_json = tmp_path / "metrics.json"

    summary = run_training_pipeline(
        dataset_csv=csv_path,
        models_dir=models_dir,
        figures_dir=figures_dir,
        metrics_json=metrics_json,
        quick=True,
    )

    assert summary["split_strategy"] == "group_independent_split"
    assert set(summary["models"].keys()) == {"svm", "rf", "knn"}
    assert metrics_json.exists()
    assert (figures_dir / "model_comparison.png").exists()
    assert (figures_dir / "confusion_matrix_svm.png").exists()
    assert (figures_dir / "pca_2d_projection.png").exists()

    loaded = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert loaded["models"]["svm"]["test_metrics"]["accuracy"] >= 0.7

    predictor = BisindoPredictor(models_dir=models_dir)
    assert set(predictor.available_models()) == {"SVM (Utama)", "Random Forest", "kNN"}
    sample_vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    sample_vec[:5] = 2.0
    lbl, conf, top3, lat_ms = predictor.predict(sample_vec, "SVM (Utama)")
    assert lbl == "A"
    assert 0.0 <= conf <= 1.0
    assert len(top3) == 3
    assert lat_ms >= 0.0

    all_preds = predictor.predict_all(sample_vec)
    assert set(all_preds.keys()) == {"SVM (Utama)", "Random Forest", "kNN"}
    assert all_preds["SVM (Utama)"][0] == "A"
