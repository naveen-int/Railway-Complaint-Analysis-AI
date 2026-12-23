
import re
import html
import unicodedata


def preprocess_text(text):
    """
    Clean railway complaint text for machine learning.
    """

    if not isinstance(text, str):
        return ""

    # Decode HTML entities
    text = html.unescape(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Keep letters, numbers and spaces
    # Remove unnecessary punctuation and symbols
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove underscores
    text = text.replace("_", " ")

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


if __name__ == "__main__":

    sample = (
        "The AC in Coach B2 is NOT working!!! "
        "Passengers are suffering."
    )

    print("Original complaint:")
    print(sample)

    print("\nProcessed complaint:")
    print(preprocess_text(sample))
