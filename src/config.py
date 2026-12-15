"""Central configuration constants for the IsyaratKu project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

KAGGLE_DATASET_ID = "agungmrf/indonesian-sign-language-bisindo"

DEFAULT_DATASET_CSV = PROCESSED_DATA_DIR / "bisindo_landmarks.csv"
DEFAULT_AUDIT_JSON = PROCESSED_DATA_DIR / "extraction_audit.json"
DEFAULT_METRICS_JSON = MODELS_DIR / "metrics_summary.json"

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

NUM_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3
HAND_FEATURE_DIM = LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
INTER_HAND_DIM = 3  # normalized (dx, dy, dz) between wrists when 2 hands detected
FEATURE_DIM = NUM_HANDS * HAND_FEATURE_DIM + INTER_HAND_DIM  # 129
FEATURE_COLUMNS = [f"f{i}" for i in range(FEATURE_DIM)]

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
RANDOM_STATE = 42
