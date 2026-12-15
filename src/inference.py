"""Real-time inference, prediction smoothing, and word-building helpers."""

from __future__ import annotations

import time
from collections import Counter, deque
from pathlib import Path

import joblib
import numpy as np

from src.config import MODELS_DIR


class BisindoPredictor:
    """Loads exported scikit-learn pipelines and runs single-frame inference."""

    MODEL_FILES = {
        "SVM (Utama)": "svm_bisindo.joblib",
        "Random Forest": "rf_bisindo.joblib",
        "kNN": "knn_bisindo.joblib",
    }

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models: dict[str, object] = {}
        for display_name, filename in self.MODEL_FILES.items():
            path = models_dir / filename
            if path.exists():
                self.models[display_name] = joblib.load(path)

    def available_models(self) -> list[str]:
        """Return display names of loaded models."""
        return list(self.models.keys())

    def predict(
        self, features: np.ndarray, model_name: str
    ) -> tuple[str, float, list[tuple[str, float]], float]:
        """Predict sign class, confidence, top-3 probabilities, and latency (ms)."""
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' is not loaded. Available: {self.available_models()}")

        model = self.models[model_name]
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)

        t0 = time.perf_counter()
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(x)[0]
            classes = model.classes_
            order = np.argsort(probs)[::-1]
            top3 = [(str(classes[i]), float(probs[i])) for i in order[:3]]
            best_label, best_conf = top3[0]
        else:
            best_label = str(model.predict(x)[0])
            best_conf = 1.0
            top3 = [(best_label, 1.0)]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return best_label, best_conf, top3, latency_ms

    def predict_all(
        self, features: np.ndarray
    ) -> dict[str, tuple[str, float, list[tuple[str, float]], float]]:
        """Run inference across all loaded models simultaneously."""
        return {name: self.predict(features, name) for name in self.models}


class PredictionSmoother:
    """Stabilizes noisy frame-level predictions using a sliding majority window."""

    def __init__(self, window_size: int = 10, min_confidence: float = 0.55) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self.min_confidence = min_confidence
        self._buffer: deque[str] = deque(maxlen=window_size)

    def update(self, label: str | None, confidence: float) -> str | None:
        """Push a frame prediction and return the smoothed label if stable."""
        if label is None or confidence < self.min_confidence:
            return None
        self._buffer.append(label)
        if len(self._buffer) < max(1, self.window_size // 2):
            return None
        most_common, count = Counter(self._buffer).most_common(1)[0]
        if count >= max(1, len(self._buffer) // 2 + 1):
            return most_common
        return None

    def reset(self) -> None:
        """Clear frame history."""
        self._buffer.clear()


class WordBuilder:
    """Appends stabilized characters into text using a dwell-time threshold."""

    def __init__(self, hold_seconds: float = 1.2) -> None:
        self.hold_seconds = hold_seconds
        self.text: str = ""
        self._candidate: str | None = None
        self._candidate_since: float = 0.0
        self._committed_candidate: str | None = None

    def update(self, stable_label: str | None, now: float | None = None) -> tuple[bool, float]:
        """Track dwell progress and commit character when held long enough.

        Returns:
            committed: True if a new character was appended during this update.
            progress: Hold progress ratio in [0.0, 1.0].
        """
        ts = time.monotonic() if now is None else now
        if stable_label is None:
            self._candidate = None
            self._committed_candidate = None
            return False, 0.0

        if stable_label != self._candidate:
            self._candidate = stable_label
            self._candidate_since = ts
            self._committed_candidate = None
            return False, 0.0

        if self._committed_candidate == stable_label:
            return False, 1.0

        elapsed = ts - self._candidate_since
        progress = min(1.0, max(0.0, elapsed / max(self.hold_seconds, 1e-3)))
        if elapsed >= self.hold_seconds:
            self.text += stable_label
            self._committed_candidate = stable_label
            return True, 1.0
        return False, progress

    def add_space(self) -> None:
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def backspace(self) -> None:
        self.text = self.text[:-1]

    def clear(self) -> None:
        self.text = ""
        self._candidate = None
        self._committed_candidate = None
