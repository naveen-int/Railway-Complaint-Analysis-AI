
import pandas as pd
from pathlib import Path

# Dataset location
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "railway_complaints.csv"

# Expected columns
EXPECTED_COLUMNS = [
    "complaint_id",
    "complaint_text",
    "category",
    "priority",
    "department",
    "sentiment",
    "train_number",
    "train_name",
    "station",
    "coach_number",
    "complaint_date"
]

EXPECTED_CATEGORIES = {
    "Train Delay", "Cleanliness", "Food Quality",
    "AC/Fan Problem", "Water Problem", "Security Issue",
    "Ticket/Reservation", "Staff Behaviour",
    "Coach Maintenance", "Medical Emergency",
    "Electrical Problem", "Station Facilities",
    "Announcement/Information", "Luggage Problem", "Other"
}

EXPECTED_PRIORITIES = {
    "Critical": 150,
    "High": 305,
    "Medium": 605,
    "Low": 440
}

EXPECTED_DEPARTMENTS = {
    "Train Delay": {"Operations"},
    "Cleanliness": {"Housekeeping"},
    "Food Quality": {"Catering"},
    "AC/Fan Problem": {"Electrical"},
    "Water Problem": {
        "Mechanical / Engineering",
        "Engineering / Station Management"
    },
    "Security Issue": {"Security"},
    "Ticket/Reservation": {"Commercial"},
    "Staff Behaviour": {"Administration"},
    "Coach Maintenance": {"Mechanical"},
    "Medical Emergency": {"Medical"},
    "Electrical Problem": {"Electrical"},
    "Station Facilities": {"Engineering / Station Management"},
    "Announcement/Information": {"Operations"},
    "Luggage Problem": {
        "Commercial",
        "Commercial / Security",
        "Security"
    },
    "Other": {"General Administration"}
}


def main():
    print("\nRAILWAY DATASET VERIFICATION")
    print("=" * 45)

    if not DATASET_PATH.exists():
        print("ERROR: Dataset file not found!")
        print(f"Expected location: {DATASET_PATH}")
        return

    df = pd.read_csv(
        DATASET_PATH,
        dtype={"train_number": "string"}
    )

    print("Dataset loaded successfully!")
    print("Shape:", df.shape)

    errors = []

    # Column validation
    if list(df.columns) != EXPECTED_COLUMNS:
        errors.append("Incorrect column names or column order.")

    # Record count
    if len(df) != 1500:
        errors.append("Expected exactly 1500 records.")

    # Missing values
    if df.isnull().any().any():
        errors.append("Missing values detected.")

    # Blank strings
    if df.astype("string").apply(
        lambda col: col.str.strip().eq("").any()
    ).any():
        errors.append("Blank values detected.")

    # Duplicate IDs
    if df["complaint_id"].duplicated().any():
        errors.append("Duplicate complaint IDs detected.")

    # Duplicate complaint text
    if df["complaint_text"].str.strip().str.casefold().duplicated().any():
        errors.append("Duplicate complaint texts detected.")

    # Category validation
    actual_categories = set(df["category"].unique())

    if actual_categories != EXPECTED_CATEGORIES:
        errors.append("Category labels do not match.")

    # Priority validation
    actual_priorities = df["priority"].value_counts().to_dict()

    if actual_priorities != EXPECTED_PRIORITIES:
        errors.append("Priority distribution does not match.")

    # Sentiment validation
    allowed_sentiments = {"Positive", "Negative", "Neutral"}

    if not set(df["sentiment"].unique()).issubset(allowed_sentiments):
        errors.append("Unexpected sentiment labels detected.")

    # Department validation
    for _, row in df.iterrows():
        allowed = EXPECTED_DEPARTMENTS.get(row["category"], set())

        if row["department"] not in allowed:
            errors.append(
                f"Department mismatch in {row['complaint_id']}"
            )
            break

    # Date validation
    dates = pd.to_datetime(df["complaint_date"], errors="coerce")

    if dates.isna().any():
        errors.append("Invalid complaint dates detected.")
    elif (
        (dates < pd.Timestamp("2025-01-01")).any()
        or (dates > pd.Timestamp("2026-12-31")).any()
    ):
        errors.append("Dates outside the expected date range.")

    # Train metadata consistency
    if df.groupby("train_number")["train_name"].nunique().gt(1).any():
        errors.append("A train number has multiple train names.")

    print("\nVERIFICATION SUMMARY")
    print("-" * 45)

    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate IDs:", df["complaint_id"].duplicated().sum())
    print("Category count:", df["category"].nunique())
    print("Priority distribution:")
    print(df["priority"].value_counts().to_string())

    if errors:
        print("\nVERIFICATION FAILED")
        for error in errors:
            print("-", error)
    else:
        print("\nALL DATASET CHECKS PASSED!")


if __name__ == "__main__":
    main()
