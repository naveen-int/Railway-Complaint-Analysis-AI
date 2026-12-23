
"""
Consolidated Training Module
AI-Based Railway Complaint Classification,
Priority Prediction and Department Recommendation System
"""

from pathlib import Path

from models.classification import train_category_model
from models.priority_prediction import train_priority_model


BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

CATEGORY_MODEL_PATH = ARTIFACT_DIR / "category_classifier.pkl"
PRIORITY_MODEL_PATH = ARTIFACT_DIR / "priority_classifier.pkl"


def train_all_models():

    print("\n" + "=" * 65)
    print("RAILWAY COMPLAINT SYSTEM - MODEL TRAINING")
    print("=" * 65)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Train category classification model
    print("\n[1/2] TRAINING CATEGORY CLASSIFICATION MODEL")
    print("-" * 65)

    train_category_model()

    if not CATEGORY_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Category classifier was not saved successfully."
        )

    print("\nCategory classifier saved successfully!")

    # Step 2: Train priority prediction model
    print("\n[2/2] TRAINING PRIORITY PREDICTION MODEL")
    print("-" * 65)

    train_priority_model()

    if not PRIORITY_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Priority classifier was not saved successfully."
        )

    print("\nPriority classifier saved successfully!")

    # Final verification
    print("\n" + "=" * 65)
    print("MODEL TRAINING SUMMARY")
    print("=" * 65)

    print("\nRequired model artifacts:")

    for model_path in [
        CATEGORY_MODEL_PATH,
        PRIORITY_MODEL_PATH
    ]:
        if model_path.exists():
            print(f"[SUCCESS] {model_path.name}")
        else:
            print(f"[FAILED] {model_path.name}")

    print("\nALL CLASSIFIER TRAINING STEPS COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":
    train_all_models()
