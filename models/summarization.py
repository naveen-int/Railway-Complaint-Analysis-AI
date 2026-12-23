
import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# --------------------------------------------------
# PRETRAINED FLAN-T5 MODEL
# --------------------------------------------------

MODEL_NAME = "google/flan-t5-small"

tokenizer = None
summarization_model = None


# --------------------------------------------------
# LOAD SUMMARIZATION MODEL
# --------------------------------------------------

def load_summarization_model():
    """
    Load the pretrained FLAN-T5 model.
    Uses CPU for inference.
    """

    global tokenizer, summarization_model

    if summarization_model is None:

        print("Loading pretrained FLAN-T5 summarization model...")
        print("The first run may take time to download the model.")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        summarization_model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME
        )

        summarization_model.to("cpu")
        summarization_model.eval()

        print("Summarization model loaded successfully!")

    return tokenizer, summarization_model


# --------------------------------------------------
# SPLIT COMPLAINT INTO SENTENCES
# --------------------------------------------------

def split_sentences(text):
    """
    Split complaint text into meaningful sentences.
    """

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# --------------------------------------------------
# IDENTIFY IMPORTANT COMPLAINT SENTENCES
# --------------------------------------------------

def extractive_summary(complaint_text):
    """
    Create a reliable summary using important sentences
    from the original complaint.

    This prevents the system from inventing or changing
    the actual complaint meaning.
    """

    sentences = split_sentences(complaint_text)

    if not sentences:
        return complaint_text

    if len(sentences) == 1:
        return sentences[0]

    problem_keywords = [
        "not working",
        "does not work",
        "stopped working",
        "damaged",
        "broken",
        "leaking",
        "blocked",
        "dirty",
        "unclean",
        "unhygienic",
        "water supply",
        "no water",
        "no electricity",
        "no power",
        "no ac",
        "not functioning",
        "malfunctioning",
        "delay",
        "delayed",
        "missing",
        "unavailable",
        "shortage",
        "overcrowded",
        "overcharging",
        "rude",
        "harassment",
        "theft",
        "emergency",
        "medical",
        "injured",
        "unsafe",
        "smell",
        "poor quality",
        "food quality",
        "complaint",
        "inconvenience"
    ]

    scored_sentences = []

    for index, sentence in enumerate(sentences):

        lower_sentence = sentence.lower()

        score = 0

        # Give importance to sentences describing the problem.
        for keyword in problem_keywords:

            if keyword in lower_sentence:
                score += 3

        # Give importance to sentences describing passenger impact.
        impact_keywords = [
            "passengers",
            "facing difficulties",
            "inconvenience",
            "discomfort",
            "suffering",
            "unsafe",
            "unhygienic",
            "serious problem"
        ]

        for keyword in impact_keywords:

            if keyword in lower_sentence:
                score += 1

        # Preserve sentences containing important railway details.
        if re.search(r'\btrain\s*(?:no\.?|number)?\s*\d+\b',
                     lower_sentence):
            score += 1

        if re.search(r'\bcoach\s*[a-z]?\d+\b',
                     lower_sentence):
            score += 1

        scored_sentences.append({
            "index": index,
            "sentence": sentence,
            "score": score
        })

    # Select the most relevant complaint sentence.
    ranked = sorted(
        scored_sentences,
        key=lambda item: (
            item["score"],
            -item["index"]
        ),
        reverse=True
    )

    selected = ranked[:2]

    # Restore the original sentence order.
    selected.sort(key=lambda item: item["index"])

    summary = " ".join(
        item["sentence"]
        for item in selected
    )

    return summary.strip()


# --------------------------------------------------
# CHECK GENERATED SUMMARY QUALITY
# --------------------------------------------------

def is_summary_reliable(original_text, generated_summary):
    """
    Reject summaries that omit important complaint details
    or produce unrelated descriptions.
    """

    if not generated_summary:
        return False

    original_words = set(
        re.findall(r'\b[a-z]{3,}\b', original_text.lower())
    )

    summary_words = set(
        re.findall(r'\b[a-z]{3,}\b', generated_summary.lower())
    )

    if len(summary_words) < 4:
        return False

    # Ensure the summary retains enough original content.
    meaningful_original = {
        word for word in original_words
        if word not in {
            "the", "and", "that", "this", "with",
            "from", "have", "has", "been", "were",
            "are", "was", "for", "they", "their",
            "there", "kindly", "please", "since"
        }
    }

    if not meaningful_original:
        return True

    overlap = (
        len(meaningful_original.intersection(summary_words))
        / len(meaningful_original)
    )

    return overlap >= 0.25


# --------------------------------------------------
# SUMMARIZE RAILWAY COMPLAINT
# --------------------------------------------------

def summarize_complaint(complaint_text):
    """
    Generate a short and meaningful railway complaint summary.

    FLAN-T5 is used when its output retains the original meaning.
    Otherwise, an extractive summary is returned.
    """

    if not isinstance(complaint_text, str):
        return ""

    complaint_text = complaint_text.strip()

    if not complaint_text:
        return ""

    # Short complaints do not need summarization.
    if len(complaint_text.split()) < 20:
        return complaint_text

    # Generate a reliable extractive fallback first.
    fallback_summary = extractive_summary(
        complaint_text
    )

    try:

        tokenizer, model = load_summarization_model()

        prompt = (
            "You are a railway passenger complaint summarization system. "
            "Write one short factual sentence describing the actual "
            "problem reported by the passenger. "
            "Preserve the specific issue and important location details. "
            "Do not describe the train journey as the problem unless "
            "the complaint specifically reports a train problem. "
            "Do not invent information. "
            "Do not remove the main complaint. "
            "Complaint: "
            + complaint_text
            + " Summary:"
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )

        with torch.no_grad():

            summary_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=80,
                num_beams=4,
                no_repeat_ngram_size=2,
                early_stopping=True
            )

        generated_summary = tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        ).strip()

        # Use generated output only when it retains enough
        # information from the original complaint.
        if is_summary_reliable(
            complaint_text,
            generated_summary
        ):

            return generated_summary

        print(
            "FLAN-T5 generated an unreliable summary. "
            "Using extractive fallback."
        )

        return fallback_summary

    except Exception:

        print(
            "Summarization model failed. "
            "Using extractive fallback."
        )

        return fallback_summary


# --------------------------------------------------
# TEST SUMMARIZATION
# --------------------------------------------------

def test_summarization():
    """
    Test summarization using railway complaint examples.
    """

    test_complaints = [

        (
            "The AC in coach B2 of train 12301 is not working properly. "
            "Passengers are experiencing extreme heat and discomfort "
            "throughout the journey. Kindly arrange immediate repair."
        ),

        (
            "The toilets in the sleeper coach are extremely dirty. "
            "There is a very bad smell and the cleaning staff have "
            "not cleaned the toilets for several hours. "
            "Passengers are facing serious inconvenience."
        ),

        (
            "The train is delayed by more than three hours. "
            "There are no proper announcements at the station. "
            "Passengers are waiting without receiving any information "
            "about the expected departure time."
        ),

        (
            "I am travelling on Train No. 12627 in Coach B2. "
            "The water supply in the washroom has not been working "
            "since the train departed. Passengers are facing difficulties, "
            "and the washroom is becoming unhygienic. Kindly arrange "
            "for the maintenance staff to resolve this issue as soon as possible."
        )
    ]

    print("\nRAILWAY COMPLAINT SUMMARIZATION")
    print("=" * 70)

    for index, complaint in enumerate(
        test_complaints,
        start=1
    ):

        summary = summarize_complaint(
            complaint
        )

        print(f"\nTEST CASE {index}")
        print("-" * 70)

        print("Original Complaint:")
        print(complaint)

        print("\nGenerated Summary:")
        print(summary)

    print("\n" + "=" * 70)
    print("COMPLAINT SUMMARIZATION TEST COMPLETED!")


if __name__ == "__main__":
    test_summarization()
