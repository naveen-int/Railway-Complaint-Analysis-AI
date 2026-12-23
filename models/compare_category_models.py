
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from models.preprocessing import preprocess_text


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "railway_complaints.csv"
AUGMENTATION_PATH = BASE_DIR / "dataset" / "cleanliness_augmentation.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)


def create_category_classifier():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=preprocess_text,
                lowercase=False,
                token_pattern=r"(?u)\b\w+\b",
                max_features=10000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )
        ),
        (
            "svm",
            LinearSVC(C=1.0, random_state=42)
        )
    ])


def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    cleanliness = report.get("Cleanliness", {})

    print("\n" + "=" * 55)
    print(model_name)
    print("=" * 55)

    print(f"Overall accuracy: {accuracy:.4f}")
    print(f"Accuracy percentage: {accuracy * 100:.2f}%")

    print("\nCleanliness performance:")
    print(f"Precision: {cleanliness.get('precision', 0):.4f}")
    print(f"Recall:    {cleanliness.get('recall', 0):.4f}")
    print(f"F1-score:  {cleanliness.get('f1-score', 0):.4f}")

    print("\nComplete classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=sorted(y_test.unique())
    ))

    return accuracy, cleanliness


def main():

    print("\nLOADING ORIGINAL DATASET")

    original_df = pd.read_csv(DATASET_PATH)

    X = original_df["complaint_text"].astype(str)
    y = original_df["category"].astype(str)

    print("Original records:", len(original_df))
    print("Categories:", y.nunique())

    # Create the same fixed split used by the original model.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nOriginal training records:", len(X_train))
    print("Original testing records:", len(X_test))

    # Train baseline model using original training data only.
    print("\nTRAINING BASELINE MODEL")

    baseline_model = create_category_classifier()
    baseline_model.fit(X_train, y_train)

    baseline_accuracy, baseline_cleanliness = evaluate_model(
        baseline_model,
        X_test,
        y_test,
        "BASELINE MODEL"
    )

    # Load classification-only augmentation fields.
    print("\nLOADING CLEANLINESS AUGMENTATION")

    augmentation_df = pd.read_csv(AUGMENTATION_PATH)

    required_columns = {"complaint_text", "category"}

    if not required_columns.issubset(augmentation_df.columns):
        raise ValueError(
            "Augmentation file must contain complaint_text and category."
        )

    augmentation_df = augmentation_df[
        ["complaint_text", "category"]
    ].dropna()

    augmentation_df["complaint_text"] = (
        augmentation_df["complaint_text"].astype(str)
    )

    augmentation_df["category"] = (
        augmentation_df["category"].astype(str)
    )

    if not (augmentation_df["category"] == "Cleanliness").all():
        raise ValueError(
            "The augmentation file contains categories other than Cleanliness."
        )

    # Check that augmentation texts do not duplicate original records.
    original_texts = set(
        X.str.strip().str.lower()
    )

    augmentation_texts = (
        augmentation_df["complaint_text"]
        .str.strip()
        .str.lower()
    )

    duplicate_count = augmentation_texts.isin(original_texts).sum()

    if duplicate_count:
        raise ValueError(
            f"{duplicate_count} augmentation texts duplicate original records. "
            "Resolve duplicates before comparing models."
        )

    print("New Cleanliness records:", len(augmentation_df))
    print("Duplicates with original dataset:", duplicate_count)

    # Add augmentation ONLY to training data.
    X_augmented = pd.concat(
        [
            X_train.reset_index(drop=True),
            augmentation_df["complaint_text"].reset_index(drop=True)
        ],
        ignore_index=True
    )

    y_augmented = pd.concat(
        [
            y_train.reset_index(drop=True),
            augmentation_df["category"].reset_index(drop=True)
        ],
        ignore_index=True
    )

    print("\nAugmented training records:", len(X_augmented))
    print("Original test records retained:", len(X_test))

    # Train experimental model.
    print("\nTRAINING AUGMENTED MODEL")

    augmented_model = create_category_classifier()
    augmented_model.fit(X_augmented, y_augmented)

    augmented_accuracy, augmented_cleanliness = evaluate_model(
        augmented_model,
        X_test,
        y_test,
        "AUGMENTED MODEL"
    )

    # Save experimental model separately.
    model_path = ARTIFACT_DIR / "category_classifier_augmented.pkl"

    import joblib
    joblib.dump(augmented_model, model_path)

    print("\n" + "=" * 55)
    print("FINAL COMPARISON")
    print("=" * 55)

    print(f"Baseline accuracy:  {baseline_accuracy * 100:.2f}%")
    print(f"Augmented accuracy: {augmented_accuracy * 100:.2f}%")

    print(
        "Baseline Cleanliness F1:",
        round(baseline_cleanliness.get("f1-score", 0), 4)
    )

    print(
        "Augmented Cleanliness F1:",
        round(augmented_cleanliness.get("f1-score", 0), 4)
    )

    print("\nExperimental model saved to:")
    print(model_path)

    print("\nOriginal category model was not modified.")


if __name__ == "__main__":
    main()
