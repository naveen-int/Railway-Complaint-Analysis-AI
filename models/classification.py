
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from models.preprocessing import preprocess_text


def create_category_classifier():
    """
    Create the railway complaint category
    classification pipeline using TF-IDF and SVM.
    """

    classifier = Pipeline([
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

    return classifier




import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "railway_complaints.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)


def train_category_model():

    print("\nLOADING DATASET")
    df = pd.read_csv(DATASET_PATH)

    X = df["complaint_text"].astype(str)
    y = df["category"]

    print("Total complaints:", len(df))
    print("Categories:", y.nunique())

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # Create classifier
    model = create_category_classifier()

    # Train model
    print("\nTRAINING SVM MODEL...")
    model.fit(X_train, y_train)

    # Predict test data
    predictions = model.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, predictions)

    print("\nMODEL EVALUATION")
    print("-" * 40)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Accuracy percentage: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save trained model
    model_path = ARTIFACT_DIR / "category_classifier.pkl"

    joblib.dump(model, model_path)

    print("\nModel saved successfully!")
    print("Location:", model_path)


if __name__ == "__main__":

    train_category_model()
