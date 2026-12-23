
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_DATASET = BASE_DIR / "dataset" / "railway_complaints.csv"
AUGMENTATION_DATASET = BASE_DIR / "dataset" / "cleanliness_augmentation.csv"

ORIGINAL_MODEL = BASE_DIR / "artifacts" / "category_classifier.pkl"
AUGMENTED_MODEL = BASE_DIR / "artifacts" / "category_classifier_augmented.pkl"


# Independent challenge examples: 30 Cleanliness and 10 other categories.
TEST_CASES = [

    # CLEANLINESS
    ("The washroom floor is covered with dirt and needs proper cleaning.", "Cleanliness"),
    ("There is a strong unpleasant smell coming from the train toilet.", "Cleanliness"),
    ("Used paper cups and food wrappers are scattered under the seats.", "Cleanliness"),
    ("The dustbin near our compartment entrance is overflowing with garbage.", "Cleanliness"),
    ("The coach windows are covered with dust and fingerprints.", "Cleanliness"),
    ("The passenger seats have visible stains and have not been cleaned.", "Cleanliness"),
    ("The floor near the washbasin is dirty and sticky.", "Cleanliness"),
    ("The toilet walls have stains and look extremely unhygienic.", "Cleanliness"),
    ("The bed sheets provided in the coach are dirty and stained.", "Cleanliness"),
    ("Garbage has been left behind in the seating area after the previous journey.", "Cleanliness"),
    ("The waiting room floor is full of dust and litter.", "Cleanliness"),
    ("The platform area has piles of rubbish near the benches.", "Cleanliness"),
    ("The passenger compartment floor has not been swept and is covered with dust.", "Cleanliness"),
    ("The coach is not being cleaned regularly during the journey.", "Cleanliness"),
    ("There are cobwebs and dust around the luggage racks.", "Cleanliness"),
    ("The toilet basin is stained and has not been washed.", "Cleanliness"),
    ("The compartment smells bad because waste has not been removed.", "Cleanliness"),
    ("The blanket supplied to me has visible dirt marks.", "Cleanliness"),
    ("The area beneath the passenger seats is full of garbage.", "Cleanliness"),
    ("The station waiting hall is dirty and needs immediate attention.", "Cleanliness"),
    ("The washroom has not been sanitized and looks very unhygienic.", "Cleanliness"),
    ("There is rubbish scattered around the drinking water area.", "Cleanliness"),
    ("The toilet floor is wet, dirty and covered with waste.", "Cleanliness"),
    ("The coach curtains are dusty and have several stains.", "Cleanliness"),
    ("The dustbins have not been emptied and waste is spilling out.", "Cleanliness"),
    ("The train compartment has a foul smell due to uncollected garbage.", "Cleanliness"),
    ("The platform benches are covered with dust and dirt.", "Cleanliness"),
    ("The toilet seat is dirty and requires proper washing.", "Cleanliness"),
    ("The floor of the passenger compartment has not been swept.", "Cleanliness"),
    ("Cockroaches and dirt were found in the coach washroom.", "Cleanliness"),

    # OTHER CATEGORIES: CONTROL EXAMPLES
    ("The lights inside coach B2 are flickering continuously.", "Electrical Problem"),
    ("The charging socket beside my seat is not supplying electricity.", "Electrical Problem"),

    ("There is no water coming from the washbasin tap.", "Water Problem"),
    ("The drinking water supply in the coach has stopped.", "Water Problem"),

    ("The toilet door lock is broken and cannot be secured.", "Coach Maintenance"),
    ("The window latch in my compartment is damaged.", "Coach Maintenance"),

    ("The meal served to passengers is cold and tastes spoiled.", "Food Quality"),
    ("The food packet contains stale bread and has an unpleasant taste.", "Food Quality"),

    ("There are no working benches available in the station waiting area.", "Station Facilities"),
    ("The station lift is not functioning for passengers.", "Station Facilities")
]


def check_for_duplicates():

    original = pd.read_csv(ORIGINAL_DATASET)
    augmentation = pd.read_csv(AUGMENTATION_DATASET)

    existing_texts = set(
        original["complaint_text"].astype(str).str.strip().str.lower()
    )

    existing_texts.update(
        augmentation["complaint_text"].astype(str).str.strip().str.lower()
    )

    test_texts = [
        complaint.strip().lower()
        for complaint, _ in TEST_CASES
    ]

    duplicates = [
        text for text in test_texts
        if text in existing_texts
    ]

    if duplicates:
        print("\nDUPLICATE TEST EXAMPLES FOUND:")
        for text in duplicates:
            print("-", text)

        raise ValueError(
            "Test examples overlap with existing dataset or augmentation."
        )

    print("Duplicate check: PASSED")
    print("Challenge examples:", len(TEST_CASES))


def evaluate_model(model, model_name):

    X_test = [complaint for complaint, _ in TEST_CASES]
    y_test = [category for _, category in TEST_CASES]

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    cleanliness_precision = precision_score(
        y_test,
        predictions,
        labels=["Cleanliness"],
        average="macro",
        zero_division=0
    )

    cleanliness_recall = recall_score(
        y_test,
        predictions,
        labels=["Cleanliness"],
        average="macro",
        zero_division=0
    )

    cleanliness_f1 = f1_score(
        y_test,
        predictions,
        labels=["Cleanliness"],
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 65)
    print(model_name)
    print("=" * 65)

    print(f"Overall accuracy: {accuracy * 100:.2f}%")
    print(f"Cleanliness precision: {cleanliness_precision:.4f}")
    print(f"Cleanliness recall:    {cleanliness_recall:.4f}")
    print(f"Cleanliness F1-score:  {cleanliness_f1:.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=sorted(set(y_test))
    ))

    print("\nIncorrect predictions:")

    errors = 0

    for complaint, expected, predicted in zip(
        X_test, y_test, predictions
    ):
        if expected != predicted:
            errors += 1
            print("\nComplaint:", complaint)
            print("Expected:", expected)
            print("Predicted:", predicted)

    if errors == 0:
        print("No incorrect predictions.")

    print("\nCorrect predictions:", len(TEST_CASES) - errors)
    print("Incorrect predictions:", errors)

    return {
        "accuracy": accuracy,
        "precision": cleanliness_precision,
        "recall": cleanliness_recall,
        "f1": cleanliness_f1
    }


def main():

    print("\nCLEANLINESS CHALLENGE EVALUATION")
    print("=" * 65)

    check_for_duplicates()

    print("\nLoading original model...")
    baseline = joblib.load(ORIGINAL_MODEL)

    print("Loading augmented model...")
    augmented = joblib.load(AUGMENTED_MODEL)

    baseline_results = evaluate_model(
        baseline,
        "ORIGINAL CATEGORY MODEL"
    )

    augmented_results = evaluate_model(
        augmented,
        "AUGMENTED CATEGORY MODEL"
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        f"{'Metric':<25}"
        f"{'Original':<18}"
        f"{'Augmented':<18}"
    )

    for metric, label in [
        ("accuracy", "Accuracy"),
        ("precision", "Cleanliness precision"),
        ("recall", "Cleanliness recall"),
        ("f1", "Cleanliness F1-score")
    ]:
        print(
            f"{label:<25}"
            f"{baseline_results[metric]:<18.4f}"
            f"{augmented_results[metric]:<18.4f}"
        )

    print("\nChallenge evaluation completed.")
    print("Neither saved model was modified.")


if __name__ == "__main__":
    main()
