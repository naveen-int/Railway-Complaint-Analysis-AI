
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models.preprocessing import preprocess_text


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "railway_complaints.csv"


# --------------------------------------------------
# DUPLICATE DETECTION FUNCTION
# --------------------------------------------------

def detect_duplicate_complaints(
    complaints,
    complaint_ids=None,
    threshold=0.70
):
    """
    Detect potentially duplicate complaints using
    TF-IDF and cosine similarity.

    Parameters:
        complaints: List of complaint descriptions.
        complaint_ids: Optional list of complaint IDs.
        threshold: Minimum similarity score (0 to 1).

    Returns:
        List of dictionaries containing similar
        complaint pairs and their similarity scores.
    """

    if not isinstance(complaints, (list, tuple)):
        raise TypeError("Complaints must be provided as a list or tuple.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if complaint_ids is not None:
        if len(complaint_ids) != len(complaints):
            raise ValueError(
                "The number of complaint IDs must match "
                "the number of complaints."
            )

    # Clean complaint descriptions.
    cleaned_complaints = [
        preprocess_text(text) for text in complaints
    ]

    # Keep only non-empty complaints while preserving
    # their original positions.
    valid_items = [
        (index, text)
        for index, text in enumerate(cleaned_complaints)
        if text.strip()
    ]

    if len(valid_items) < 2:
        return []

    valid_indices = [item[0] for item in valid_items]
    valid_texts = [item[1] for item in valid_items]

    # --------------------------------------------------
    # TF-IDF FEATURE EXTRACTION
    # --------------------------------------------------

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(valid_texts)

    except ValueError:
        # Handles cases where no usable vocabulary exists.
        return []

    # --------------------------------------------------
    # COSINE SIMILARITY
    # --------------------------------------------------

    similarity_matrix = cosine_similarity(tfidf_matrix)

    duplicate_pairs = []

    # Compare each complaint with the remaining complaints.
    for i in range(len(valid_indices)):

        for j in range(i + 1, len(valid_indices)):

            similarity_score = similarity_matrix[i, j]

            if similarity_score >= threshold:

                original_index_1 = valid_indices[i]
                original_index_2 = valid_indices[j]

                if complaint_ids is not None:
                    complaint_id_1 = complaint_ids[original_index_1]
                    complaint_id_2 = complaint_ids[original_index_2]
                else:
                    complaint_id_1 = original_index_1 + 1
                    complaint_id_2 = original_index_2 + 1

                duplicate_pairs.append({
                    "complaint_id_1": complaint_id_1,
                    "complaint_id_2": complaint_id_2,
                    "complaint_1": complaints[original_index_1],
                    "complaint_2": complaints[original_index_2],
                    "similarity_score": round(
                        float(similarity_score), 4
                    ),
                    "similarity_percentage": round(
                        float(similarity_score) * 100, 2
                    )
                })

    # Display the most similar pairs first.
    duplicate_pairs.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    return duplicate_pairs


# --------------------------------------------------
# DATASET DUPLICATE DETECTION
# --------------------------------------------------

def detect_dataset_duplicates(threshold=0.70):
    """
    Load the railway complaint dataset and identify
    potentially similar complaint pairs.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("\nLOADING RAILWAY COMPLAINT DATASET")

    dataframe = pd.read_csv(DATASET_PATH)

    required_columns = ["complaint_id", "complaint_text"]

    for column in required_columns:
        if column not in dataframe.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    complaints = dataframe["complaint_text"].fillna("").tolist()
    complaint_ids = dataframe["complaint_id"].tolist()

    print("Total complaints:", len(complaints))
    print("Similarity threshold:", threshold)

    duplicate_pairs = detect_duplicate_complaints(
        complaints=complaints,
        complaint_ids=complaint_ids,
        threshold=threshold
    )

    print("\nDUPLICATE DETECTION RESULTS")
    print("-" * 60)

    print("Potential duplicate pairs found:", len(duplicate_pairs))

    if duplicate_pairs:

        print("\nTOP SIMILAR COMPLAINT PAIRS")

        for pair in duplicate_pairs[:10]:

            print("\nComplaint ID 1:", pair["complaint_id_1"])
            print("Complaint ID 2:", pair["complaint_id_2"])

            print(
                "Similarity:",
                str(pair["similarity_percentage"]) + "%"
            )

            print("Complaint 1:", pair["complaint_1"])
            print("Complaint 2:", pair["complaint_2"])

    else:
        print("No potential duplicate pairs found.")

    print("\nDATASET DUPLICATE DETECTION COMPLETED!")

    return duplicate_pairs


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    test_complaints = [
        "The AC is not working in coach B2.",
        "The AC in coach B2 is not functioning.",
        "The food quality is very poor.",
        "The food served to passengers is very poor.",
        "The train is delayed by two hours.",
        "The station lift is not working."
    ]

    test_ids = [
        "TEST001",
        "TEST002",
        "TEST003",
        "TEST004",
        "TEST005",
        "TEST006"
    ]

    print("\nDUPLICATE COMPLAINT DETECTION TEST")
    print("=" * 60)

    results = detect_duplicate_complaints(
        complaints=test_complaints,
        complaint_ids=test_ids,
        threshold=0.70
    )

    if results:

        print("\nPOTENTIAL DUPLICATES FOUND")

        for result in results:

            print("\nComplaint ID 1:", result["complaint_id_1"])
            print("Complaint ID 2:", result["complaint_id_2"])

            print(
                "Similarity:",
                str(result["similarity_percentage"]) + "%"
            )

            print("Complaint 1:", result["complaint_1"])
            print("Complaint 2:", result["complaint_2"])

    else:
        print("\nNo potential duplicates found.")

    print("\n" + "=" * 60)
    print("DUPLICATE DETECTION TEST COMPLETED!")
