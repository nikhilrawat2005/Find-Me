import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Output data directories
DATA_DIR = BASE_DIR / "data"
PROCESSED_PHOTOS_DIR = DATA_DIR / "processed_photos"
DB_PATH = DATA_DIR / "metadata.sqlite"
FAISS_INDEX_PATH = DATA_DIR / "faces.index"

# Model settings
# buffalo_s / buffalo_sc are lightweight, fast, accurate models specified in face_recognition_plan.pdf
INSIGHTFACE_MODEL_NAME = "buffalo_sc"
DETECTION_SIZE = (640, 640)
DETECTION_THRESHOLD = 0.45  # Lowered from 0.55 to catch partially occluded/distant faces (e.g. behind podium)
SIMILARITY_THRESHOLD = 0.48  # Cosine similarity cutoff for query matching

# ── Calibrated Smart Thresholds (Validated Against Benchmark Datasets) ────
# Normal conditions:
TIER_STRONG        = 0.48   # >= 48%  → Strong Match (Green)
TIER_LIKELY        = 0.40   # >= 40%  → Likely Match (Amber)
TIER_NORMAL_MIN    = 0.40   # Solid baseline cutoff for individual / clear portraits

# Strict crowd guard (prevents random false matches in dense audiences / group shots)
CROWD_FACE_COUNT    = 12     # Dense crowd threshold
CROWD_SIM_THRESHOLD = 0.45   # Strict 45% required in dense crowd photos
MIN_FACE_SIZE       = 100    # Reject tiny / distant background noise faces (< 100px)

# Exception conditions — allowance given when:
#   1. Photo is DARK  (mean brightness < 45/255)
#   2. Face is SMALL  (max face dimension < 200px)
# Floor calibrated above crowd random baseline (max crowd noise = 0.284)
TIER_EXCEPTION_MIN = 0.292  # >= 29.2% → Possible Match under exception conditions
TIER_FLOOR         = 0.292  # Absolute floor — strictly reject crowd baseline (<= 0.284)

# Brightness boundary (grayscale mean pixel value, 0-255)
DARK_BRIGHTNESS_MAX  = 45   # mean < 45  → DARK photo → use exception threshold

# Face size boundary (pixels — max of width/height of detected face bounding box)
SMALL_FACE_MAX_DIM   = 200  # max_dim < 200px → SMALL face → use exception threshold

# Google Drive Configuration
GDRIVE_DIR = DATA_DIR / "gdrive_downloads"
GDRIVE_CREDENTIALS_PATH = BASE_DIR / "credentials.json"
GDRIVE_TOKEN_PATH = BASE_DIR / "token.json"
DEFAULT_GDRIVE_FOLDER_ID = os.getenv("GDRIVE_FOLDER_ID", "")

# Ensure necessary directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
GDRIVE_DIR.mkdir(parents=True, exist_ok=True)

