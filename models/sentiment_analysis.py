
from transformers import pipeline


# Pretrained DistilBERT sentiment model
MODEL_NAME = (
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
)

# Confidence threshold for uncertain predictions
CONFIDENCE_THRESHOLD = 0.60

# Load the model only once
sentiment_pipeline = None


def load_sentiment_model():
    """
    Load the pretrained DistilBERT sentiment model.
    Uses CPU for inference.
    """
    global sentiment_pipeline

    if sentiment_pipeline is None:
        print("Loading pretrained DistilBERT sentiment model...")

        sentiment_pipeline = pipeline(
            task="text-classification",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            device=-1
        )

        print("Sentiment model loaded successfully!")

    return sentiment_pipeline


def normalize_sentiment(label):
    """
    Convert model labels into standard sentiment labels.
    """
    label = label.upper()

    if "POSITIVE" in label:
        return "Positive"

    if "NEGATIVE" in label:
        return "Negative"

    if "NEUTRAL" in label:
        return "Neutral"

    return "Neutral"


def analyze_sentiment(complaint_text):
    """
    Analyze complaint sentiment using DistilBERT.

    Low-confidence predictions are assigned Neutral
    and flagged for officer review.

    Returns:
        sentiment: Final sentiment
        model_sentiment: Original model prediction
        confidence: Model confidence
        needs_review: Whether human review is recommended
    """

    if not isinstance(complaint_text, str):
        return {
            "sentiment": "Neutral",
            "model_sentiment": "Neutral",
            "confidence": 0.0,
            "needs_review": True
        }

    complaint_text = complaint_text.strip()

    if not complaint_text:
        return {
            "sentiment": "Neutral",
            "model_sentiment": "Neutral",
            "confidence": 0.0,
            "needs_review": True
        }

    model = load_sentiment_model()

    result = model(
        complaint_text,
        truncation=True,
        max_length=512
    )[0]

    model_sentiment = normalize_sentiment(result["label"])
    confidence = round(float(result["score"]), 4)

    # Apply confidence-based fallback
    if confidence < CONFIDENCE_THRESHOLD:
        final_sentiment = "Neutral"
        needs_review = True
    else:
        final_sentiment = model_sentiment
        needs_review = False

    return {
        "sentiment": final_sentiment,
        "model_sentiment": model_sentiment,
        "confidence": confidence,
        "needs_review": needs_review
    }


def test_sentiment_analysis():
    """
    Test sentiment analysis using sample railway complaints.
    """

    test_complaints = [
        "The railway staff were very helpful and polite.",
        "The coach is extremely dirty and smells terrible.",
        "The train arrived at the station.",
        "The food quality is very poor.",
        "Thank you for providing excellent service."
    ]

    print("\nRAILWAY COMPLAINT SENTIMENT ANALYSIS")
    print("=" * 65)

    for index, complaint in enumerate(test_complaints, start=1):

        result = analyze_sentiment(complaint)

        print(f"\nTEST CASE {index}")
        print("-" * 65)
        print("Complaint:", complaint)
        print("Model Prediction:", result["model_sentiment"])
        print("Final Sentiment:", result["sentiment"])
        print("Confidence:", result["confidence"])
        print("Needs Officer Review:", result["needs_review"])

    print("\n" + "=" * 65)
    print("SENTIMENT ANALYSIS TEST COMPLETED!")


if __name__ == "__main__":
    test_sentiment_analysis()
