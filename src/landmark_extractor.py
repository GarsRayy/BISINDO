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


def _hand_scale(landmarks: np.ndarray) -> float:
    """Compute wrist-centered maximum Euclidean span of a hand."""
    centered = landmarks - landmarks[0:1, :]
    return float(np.max(np.linalg.norm(centered, axis=1)))


def filter_resting_hands(
    hands: Sequence[np.ndarray],
    handedness: Sequence[str] | None = None,
) -> tuple[list[np.ndarray], list[str] | None]:
    """Drop a resting lap/table hand when one hand is raised and the other sits low."""
    pts_list = [np.asarray(h, dtype=np.float32) for h in hands[:NUM_HANDS]]
    lbl_list = list(handedness[:NUM_HANDS]) if handedness is not None else None
    if len(pts_list) != 2:
        return pts_list, lbl_list

    y0 = float(pts_list[0][0, 1])
    y1 = float(pts_list[1][0, 1])
    if abs(y1 - y0) > 0.25 and max(y0, y1) > 0.58:
        keep_idx = 0 if y0 < y1 else 1
        kept_hands = [pts_list[keep_idx]]
        kept_labels = [lbl_list[keep_idx]] if lbl_list is not None else None
        return kept_hands, kept_labels
    return pts_list, lbl_list


def normalize_single_hand(landmarks: np.ndarray, mirror_x: bool = False) -> np.ndarray:
    """Normalize a single hand's (21, 3) landmarks for translation and scale invariance."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (LANDMARKS_PER_HAND, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmarks shape {(LANDMARKS_PER_HAND, COORDS_PER_LANDMARK)}, got {pts.shape}"
        )

    centered = pts - pts[0:1, :]
    if mirror_x:
        centered[:, 0] *= -1.0
    scale = _hand_scale(pts)
    if scale < 1e-6:
        return np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
    return (centered / scale).reshape(-1).astype(np.float32)


def normalize_two_hand_landmarks(
    hands: Sequence[np.ndarray],
    handedness: Sequence[str] | None = None,
    filter_resting: bool = False,
) -> np.ndarray:
    """Build a fixed 129-D feature vector from 0, 1, or 2 detected hand landmark arrays.

    - Optionally filters a resting lap hand when filter_resting=True.
    - When 1 hand remains, left-hand x-coordinates are mirrored so 1-hand signs are
      invariant to left- vs right-handed signers.
    - When 2 hands remain, they are sorted left-to-right by wrist x-coordinate and the
      final 3 features encode the scale-normalized relative wrist offset.
    """
    output = np.zeros(FEATURE_DIM, dtype=np.float32)
    if not hands:
        return output

    if filter_resting:
        active_hands, active_labels = filter_resting_hands(hands, handedness)
    else:
        active_hands = [np.asarray(h, dtype=np.float32) for h in hands[:NUM_HANDS]]
        active_labels = list(handedness[:NUM_HANDS]) if handedness is not None else None

    if len(active_hands) == 1:
        mirror = bool(active_labels and active_labels[0].lower() == "left")
        output[:HAND_FEATURE_DIM] = normalize_single_hand(active_hands[0], mirror_x=mirror)
        return output

    sorted_hands = sorted(active_hands, key=lambda arr: float(arr[0, 0]))
    for idx, hand_pts in enumerate(sorted_hands):
        start = idx * HAND_FEATURE_DIM
        output[start : start + HAND_FEATURE_DIM] = normalize_single_hand(hand_pts)

    mean_scale = 0.5 * (_hand_scale(sorted_hands[0]) + _hand_scale(sorted_hands[1]))
    if mean_scale >= 1e-6:
        offset = (sorted_hands[1][0] - sorted_hands[0][0]) / mean_scale
        output[NUM_HANDS * HAND_FEATURE_DIM :] = offset.astype(np.float32)
    return output


class HandLandmarkExtractor:
    """Wrapper around MediaPipe Hands for consistent offline and real-time extraction."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        filter_resting: bool = False,
    ) -> None:
        import cv2
        import mediapipe as mp

        self._cv2 = cv2
        self._filter_resting = filter_resting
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
        """Extract normalized 129-D hand landmarks from a BGR image.

        Returns:
            features: 129-D float32 array if at least one hand is detected, else None.
            annotated_bgr: Copy with drawn hand skeleton when draw=True, else original.
            num_hands: Number of active hands retained (0, 1, or 2).
        """
        rgb = self._cv2.cvtColor(image_bgr, self._cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        annotated = image_bgr.copy() if draw else image_bgr
        if not results.multi_hand_landmarks:
            return None, annotated, 0

        raw_hands: list[np.ndarray] = []
        hand_labels: list[str] = []
        handedness_list = results.multi_handedness or []
        for idx, hand_lm in enumerate(results.multi_hand_landmarks[:NUM_HANDS]):
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark],
                dtype=np.float32,
            )
            raw_hands.append(coords)
            lbl = (
                handedness_list[idx].classification[0].label
                if idx < len(handedness_list) and handedness_list[idx].classification
                else "Right"
            )
            hand_labels.append(lbl)
            if draw:
                self._mp_draw.draw_landmarks(
                    annotated,
                    hand_lm,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )

        if self._filter_resting:
            kept_hands, kept_labels = filter_resting_hands(raw_hands, hand_labels)
        else:
            kept_hands, kept_labels = raw_hands, hand_labels
        features = normalize_two_hand_landmarks(
            kept_hands, kept_labels, filter_resting=self._filter_resting
        )
        return features, annotated, len(kept_hands)
