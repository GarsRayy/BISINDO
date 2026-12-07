"""MediaPipe hand landmark extraction and invariant normalization."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.config import (
    COORDS_PER_LANDMARK,
    FEATURE_DIM,
    HAND_FEATURE_DIM,
    LANDMARKS_PER_HAND,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    NUM_HANDS,
)


def normalize_single_hand(landmarks: np.ndarray) -> np.ndarray:
    """Normalize a single hand's (21, 3) landmarks for translation and scale invariance."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (LANDMARKS_PER_HAND, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmarks shape {(LANDMARKS_PER_HAND, COORDS_PER_LANDMARK)}, got {pts.shape}"
        )

    centered = pts - pts[0:1, :]
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-6:
        return np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
    return (centered / scale).reshape(-1).astype(np.float32)


def normalize_two_hand_landmarks(hands: Sequence[np.ndarray]) -> np.ndarray:
    """Build a fixed 126-D feature vector from 0, 1, or 2 detected hand landmark arrays.

    When two hands are present, they are sorted left-to-right by wrist x-coordinate so
    slot ordering remains deterministic across frames and mirroring settings.
    """
    output = np.zeros(FEATURE_DIM, dtype=np.float32)
    if not hands:
        return output

    sorted_hands = sorted(
        (np.asarray(h, dtype=np.float32) for h in hands[:NUM_HANDS]),
        key=lambda arr: float(arr[0, 0]),
    )
    for idx, hand_pts in enumerate(sorted_hands):
        start = idx * HAND_FEATURE_DIM
        output[start : start + HAND_FEATURE_DIM] = normalize_single_hand(hand_pts)
    return output


class HandLandmarkExtractor:
    """Wrapper around MediaPipe Hands for consistent offline and real-time extraction."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
    ) -> None:
        import cv2
        import mediapipe as mp

        self._cv2 = cv2
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def __enter__(self) -> "HandLandmarkExtractor":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release MediaPipe graph resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def extract_from_bgr(
        self, image_bgr: np.ndarray, draw: bool = False
    ) -> tuple[np.ndarray | None, np.ndarray, int]:
        """Extract normalized 126-D hand landmarks from a BGR image.

        Returns:
            features: 126-D float32 array if at least one hand is detected, else None.
            annotated_bgr: Copy with drawn hand skeleton when draw=True, else original.
            num_hands: Number of detected hands (0, 1, or 2).
        """
        rgb = self._cv2.cvtColor(image_bgr, self._cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        annotated = image_bgr.copy() if draw else image_bgr
        if not results.multi_hand_landmarks:
            return None, annotated, 0

        raw_hands: list[np.ndarray] = []
        for hand_lm in results.multi_hand_landmarks[:NUM_HANDS]:
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark],
                dtype=np.float32,
            )
            raw_hands.append(coords)
            if draw:
                self._mp_draw.draw_landmarks(
                    annotated,
                    hand_lm,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )

        features = normalize_two_hand_landmarks(raw_hands)
        return features, annotated, len(raw_hands)
