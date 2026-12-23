
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SECRET_KEY = os.environ.get(
    "SECRET_KEY",
    --
)

DEBUG = os.environ.get("DEBUG", "False").lower() == "true"

DATASET_DIR = BASE_DIR / "dataset"
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATASET_PATH = DATASET_DIR / "railway_complaints.csv"

DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "railway_complaints.db"

UPLOAD_DIR = BASE_DIR / "uploads"
COMPLAINT_UPLOAD_DIR = UPLOAD_DIR / "complaints"
DOCUMENT_UPLOAD_DIR = UPLOAD_DIR / "documents"
DATASET_UPLOAD_DIR = UPLOAD_DIR / "datasets"

MAX_CONTENT_LENGTH = 16 * 1024 * 1024

CATEGORY_MODEL_PATH = ARTIFACT_DIR / "category_classifier_augmented.pkl"
PRIORITY_MODEL_PATH = ARTIFACT_DIR / "priority_classifier.pkl"

for directory in [
    DATASET_DIR,
    ARTIFACT_DIR,
    DATABASE_DIR,
    UPLOAD_DIR,
    COMPLAINT_UPLOAD_DIR,
    DOCUMENT_UPLOAD_DIR,
    DATASET_UPLOAD_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
