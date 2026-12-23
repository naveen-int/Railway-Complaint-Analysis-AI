
import pandas as pd
from pathlib import Path
import shutil

DATASET_PATH = Path("dataset/railway_complaints.csv")
BACKUP_PATH = Path("dataset/railway_complaints_backup.csv")
OUTPUT_PATH = Path("dataset/cleanliness_augmentation.csv")

# 50 varied Cleanliness complaint descriptions.
complaints = [
    "The toilet floor in the railway coach is covered with dirt and needs cleaning.",
    "The washroom has an unpleasant smell and has clearly not been cleaned.",
    "Garbage is scattered near the seats in our compartment.",
    "The dustbin in the coach is overflowing with waste.",
    "The windows inside the compartment are covered with dust and stains.",
    "The passenger seating area is dirty and needs proper cleaning.",
    "The floor near the entrance of the coach is sticky and unhygienic.",
    "The washbasin area is covered with dirt and leftover waste.",
    "The toilet walls have stains and are in an unhygienic condition.",
    "The mirror inside the washroom is covered with dirt.",
    "The coach has not been cleaned properly before the journey.",
    "Food wrappers and plastic waste are scattered under the seats.",
    "The floor of the compartment has accumulated dust and mud.",
    "The toilet smells very bad because it has not been cleaned.",
    "The dustbin near the coach entrance is full and waste is lying around it.",
    "The berth and surrounding area are covered with dust.",
    "The washroom door and nearby surfaces are dirty and stained.",
    "The passage between the seats has rubbish scattered across it.",
    "The coach floor is dirty and needs immediate housekeeping attention.",
    "The toilet seat is visibly dirty and has not been sanitised.",
    "The waiting room floor at the station is covered with litter.",
    "Garbage has been left unattended on the railway platform.",
    "The station waiting area has dirty floors and overflowing dustbins.",
    "The platform seating area is covered with dust and waste.",
    "The station corridor has not been cleaned properly.",
    "The public toilet at the station is dirty and has a foul smell.",
    "The platform near the food stalls is littered with plastic cups and wrappers.",
    "The station waiting hall has accumulated dust and rubbish.",
    "The washroom at the railway station needs proper cleaning.",
    "Waste is scattered around the dustbins on the platform.",
    "The coach windows have dirty marks that obstruct visibility.",
    "The floor beneath the berths is full of dust and discarded wrappers.",
    "The blanket provided in the coach has visible dirt stains.",
    "The bedsheet supplied to passengers appears dirty and unwashed.",
    "The pillow cover has stains and needs to be replaced with a clean one.",
    "Cobwebs and dust have accumulated in the corners of the compartment.",
    "The coach ceiling and fans are covered with layers of dust.",
    "The area around the toilet entrance is dirty and smells unpleasant.",
    "The urinal area has not been cleaned and has a strong foul smell.",
    "The washroom floor is covered with stains and accumulated dirt.",
    "The compartment has leftover food waste and an unpleasant smell.",
    "The cleaning staff have not removed the rubbish from the coach.",
    "The dustbin has not been emptied and waste is spilling onto the floor.",
    "The train compartment is dusty and requires proper housekeeping.",
    "The station staircase has litter and dirt scattered across the steps.",
    "The platform waiting area has not been swept and cleaned.",
    "The toilet basin is stained and covered with dirt.",
    "The coach passage is dirty, with paper and plastic waste lying around.",
    "The washroom surfaces are unhygienic and need thorough cleaning.",
    "The passenger compartment has accumulated dirt and needs immediate cleaning."
]

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = [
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

    if list(df.columns) != required_columns:
        raise ValueError(
            "Dataset columns do not match the expected 11-column schema."
        )

    if len(df) != 1500:
        raise ValueError(
            f"Expected 1500 original records, found {len(df)}. "
            "Review the dataset before continuing."
        )

    cleanliness_rows = df[df["category"] == "Cleanliness"]

    if cleanliness_rows.empty:
        raise ValueError("No existing Cleanliness records found.")

    # Preserve an original backup before preparing additional records.
    if not BACKUP_PATH.exists():
        shutil.copy2(DATASET_PATH, BACKUP_PATH)
        print(f"Original dataset backup created: {BACKUP_PATH}")
    else:
        print(f"Existing backup preserved: {BACKUP_PATH}")

    # Use existing Cleanliness metadata to avoid inventing train details.
    new_rows = []

    for i, complaint_text in enumerate(complaints):
        source = cleanliness_rows.iloc[i % len(cleanliness_rows)]

        row = source.copy()
        row["complaint_id"] = f"C{1501 + i:03d}"
        row["complaint_text"] = complaint_text
        row["category"] = "Cleanliness"
        row["department"] = "Housekeeping"
        row["sentiment"] = "Negative"

        new_rows.append(row)

    augmentation = pd.DataFrame(new_rows, columns=required_columns)

    # Validate the new records before saving.
    if augmentation.isnull().any().any():
        raise ValueError("Missing values detected in new records.")

    if augmentation["complaint_id"].duplicated().any():
        raise ValueError("Duplicate IDs detected in new records.")

    if set(augmentation["category"]) != {"Cleanliness"}:
        raise ValueError("Unexpected category found.")

    if set(augmentation["department"]) != {"Housekeeping"}:
        raise ValueError("Unexpected department found.")

    if not set(augmentation["priority"]).issubset(
        set(df["priority"].unique())
    ):
        raise ValueError("Invalid priority value found.")

    if not set(augmentation["sentiment"]).issubset(
        set(df["sentiment"].unique())
    ):
        raise ValueError("Invalid sentiment value found.")

    if augmentation["complaint_id"].isin(df["complaint_id"]).any():
        raise ValueError("New complaint IDs already exist in original data.")

    augmentation.to_csv(OUTPUT_PATH, index=False)

    print("\nAUGMENTATION PREPARATION SUCCESSFUL")
    print("Original records:", len(df))
    print("New Cleanliness records:", len(augmentation))
    print("Original dataset modified: No")
    print("New file:", OUTPUT_PATH)

    print("\nNEW CATEGORY COUNTS")
    print(augmentation["category"].value_counts().to_string())

    print("\nNEW PRIORITY COUNTS")
    print(augmentation["priority"].value_counts().to_string())

    print("\nNEW RECORD PREVIEW")
    print(
        augmentation[
            ["complaint_id", "complaint_text", "priority", "department"]
        ].head(5).to_string(index=False)
    )

if __name__ == "__main__":
    main()

