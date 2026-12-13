from pathlib import Path

# ==========================================
# PROJECT ROOT & PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CWRU_RAW_DIR = PROJECT_ROOT / "datasets" / "cwru"
IMS_1ST_TEST_DIR = PROJECT_ROOT / "datasets" / "ims" / "1st_test"

PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
TRAIN_DIR = str(PROCESSED_DIR / "dataset_gray" / "train")
TEST_DIR = str(PROCESSED_DIR / "dataset_gray" / "test")
MEDIUM_TEST_DIR = str(PROCESSED_DIR / "dataset_medium")
HARD_TEST_DIR = str(PROCESSED_DIR / "dataset_hard")

CLEAN_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed_clean"
CLEAN_SPECTROGRAM_DIR = CLEAN_PROCESSED_DIR / "dataset"
CLEAN_GRAY_DIR = CLEAN_PROCESSED_DIR / "dataset_gray"
CLEAN_TRAIN_DIR = CLEAN_GRAY_DIR / "train"
CLEAN_TEST_DIR = CLEAN_GRAY_DIR / "test"

CWRU_MANIFEST_PATH = PROJECT_ROOT / "configs" / "cwru_split_manifest.json"
MODEL_SAVE_PATH = str(PROJECT_ROOT / "models" / "bearing_cnn.pth")
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ==========================================
# SIGNAL / SPECTROGRAM SETTINGS
# ==========================================

FS = 12000
IMS_FS = 20000
WINDOW_SIZE = 12000
STEP_SIZE = 9000
NPERSEG = 256
NOVERLAP = 128

# ==========================================
# IMAGE SETTINGS
# ==========================================

IMAGE_SIZE = 128

# ==========================================
# TRAINING SETTINGS
# ==========================================

BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_EPOCHS = 10

# ==========================================
# CLASS NAMES (Matches ImageFolder alphabetical order)
# ==========================================

CLASS_NAMES = [
    "ball",
    "inner",
    "normal",
    "outer",
]
