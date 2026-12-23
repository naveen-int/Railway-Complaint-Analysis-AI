
import re
import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from models.preprocessing import preprocess_text
from models.emergency_rules import check_emergency


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "railway_complaints.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)


def contains_explicit_security_threat(text):
    """
    Detect explicit threats to passenger safety.

    These complaints should receive High priority
    unless emergency rules classify them as Critical.
    """

    text = text.lower()

    security_patterns = [
        r"\bbeing threatened\b",
        r"\bthreatened by\b",
        r"\bthreatening passengers\b",
        r"\bthreatening a passenger\b",
        r"\bthreatening another passenger\b",
        r"\bthreatened to attack\b",
        r"\bafraid for (?:their|his|her) safety\b",
        r"\bphysical assault\b",
        r"\bpassenger attacked\b",
        r"\bpassenger was attacked\b",
        r"\battacked by\b",
        r"\bassaulted\b",
        r"\brobbery\b",
        r"\bmolestation\b",
        r"\bsexual harassment\b",
        r"\barmed person\b",
        r"\bcarrying a knife\b",
        r"\bcarrying a blade\b",
        r"\bwaving a knife\b",
        r"\bwaving a blade\b",
        r"\bbrandishing (?:a )?(?:knife|blade|gun|weapon)\b",
        r"\bthreat to passenger safety\b",
        r"\bpassenger safety is at risk\b"
    ]

    negation_patterns = [
        r"\bno\b",
        r"\bnot\b",
        r"\bnever\b",
        r"\bwithout\b",
        r"\bfalse alarm\b",
        r"\bruled out\b"
    ]

    for pattern in security_patterns:

        match = re.search(pattern, text)

        if not match:
            continue

        preceding_text = text[:match.start()]

        clauses = re.split(r"[.!?;\n]+", preceding_text)

        preceding_clause = clauses[-1] if clauses else ""

        preceding_words = preceding_clause.split()[-6:]

        preceding_context = " ".join(preceding_words)

        is_negated = any(
            re.search(
                negation + r"(?:\s+\w+){0,4}\s*$",
                preceding_context
            )
            for negation in negation_patterns
        )

        if is_negated:
            continue

        return True

    return False


def create_priority_classifier():
    """
    Create a priority prediction pipeline
    using TF-IDF and Random Forest.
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
            "random_forest",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        )
    ])

    return classifier


def train_priority_model():
    """
    Train and evaluate the Random Forest
    priority classification model.
    """

    print("\nLOADING DATASET")

    df = pd.read_csv(DATASET_PATH)

    X = df["complaint_text"].astype(str)
    y = df["priority"]

    print("Total complaints:", len(df))
    print("Priority levels:", y.nunique())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    model = create_priority_classifier()

    print("\nTRAINING RANDOM FOREST MODEL...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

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

    model_path = ARTIFACT_DIR / "priority_classifier.pkl"

    joblib.dump(model, model_path)

    print("\nPriority model saved successfully!")
    print("Location:", model_path)


def predict_priority(text):
    """
    Predict complaint priority using Random Forest
    and apply emergency and passenger-safety rules.

    Priority logic:
    1. Confirmed emergency -> Critical
    2. Explicit passenger safety threat -> High
    3. Other complaints -> ML-predicted priority
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Complaint text cannot be empty.")

    model_path = ARTIFACT_DIR / "priority_classifier.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            "Priority model not found. Train the model first."
        )

    model = joblib.load(model_path)

    emergency_result = check_emergency(text)

    predicted_priority = model.predict([text])[0]

    security_threat = contains_explicit_security_threat(text)

    # Confirmed emergencies always receive Critical priority.
    if emergency_result["is_emergency"]:
        final_priority = "Critical"

    # Explicit passenger safety threats receive High priority.
    elif security_threat:
        final_priority = "High"

    # Other complaints retain the ML prediction.
    else:
        final_priority = predicted_priority

    return {
        "predicted_priority": predicted_priority,
        "final_priority": final_priority,
        "is_emergency": emergency_result["is_emergency"],
        "needs_urgent_review": (
            emergency_result["needs_urgent_review"]
            or security_threat
        ),
        "emergency_reason": emergency_result["reason"]
    }


if __name__ == "__main__":

    # Training is performed only when this file is
    # deliberately executed as a module.
    train_priority_model()

    print("\nPRIORITY PREDICTION TEST")
    print("-" * 50)

    test_complaints = [
        "A passenger is suffering from a heart attack.",
        "There is a fire inside coach B2.",
        "The food quality is very poor.",
        "The train is delayed by two hours.",
        "There might be a fire inside the coach.",
        "There is no fire inside coach B2.",
        "A passenger is being threatened by an unknown person inside coach S2. The passenger is afraid for their safety and urgently requests railway police assistance."
    ]

    for complaint in test_complaints:

        result = predict_priority(complaint)

        print("\nComplaint:", complaint)
        print("ML prediction:", result["predicted_priority"])
        print("Final priority:", result["final_priority"])
        print("Emergency:", result["is_emergency"])
        print("Urgent review:", result["needs_urgent_review"])
        print("Reason:", result["emergency_reason"])
