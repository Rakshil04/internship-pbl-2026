"""Central configuration for the Plant Disease Detection System."""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
SAMPLE_IMAGES_DIR = BASE_DIR / "sample_images"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Saved artifact paths
TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "val.csv"
TEST_CSV = SPLITS_DIR / "test.csv"
DATASET_CSV = SPLITS_DIR / "dataset_metadata.csv"

DL_MODEL_PATH = MODELS_DIR / "plant_disease_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.csv"
DL_METRICS_PATH = MODELS_DIR / "dl_metrics.json"
CLASSIFICATION_REPORT_PATH = MODELS_DIR / "classification_report.csv"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.csv"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_ml_model.joblib"
BASELINE_METRICS_PATH = MODELS_DIR / "baseline_metrics.json"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"
PREDICTION_HISTORY_PATH = DATA_DIR / "prediction_history.csv"

# Image & training defaults
IMG_SIZE = (160, 160)
IMG_CHANNELS = 3
BATCH_SIZE = 16
DEFAULT_EPOCHS = 12
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5
RANDOM_SEED = 42

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Valid image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Default PlantVillage-compatible classes for quickstart synthetic dataset
DEFAULT_CLASSES = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
]


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        SPLITS_DIR,
        SAMPLE_IMAGES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
