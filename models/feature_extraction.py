
from sklearn.feature_extraction.text import TfidfVectorizer
from models.preprocessing import preprocess_text


def create_tfidf_vectorizer():
    """
    Create TF-IDF vectorizer for railway complaints.
    """

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    return vectorizer


if __name__ == "__main__":

    complaints = [
        "AC is not working in coach B2",
        "The AC problem is causing discomfort",
        "Food quality is very poor",
        "Train is delayed by two hours",
        "There is no drinking water in the coach",
        "Security staff helped the passengers"
    ]

    cleaned_complaints = [
        preprocess_text(text)
        for text in complaints
    ]

    vectorizer = create_tfidf_vectorizer()

    features = vectorizer.fit_transform(cleaned_complaints)

    print("TF-IDF FEATURE EXTRACTION")
    print("-" * 40)

    print("Number of complaints:", len(complaints))
    print("Feature matrix shape:", features.shape)
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    print("\nSample vocabulary:")
    print(list(vectorizer.vocabulary_.keys())[:15])

    print("\nTF-IDF extraction completed successfully!")
