
import re
import spacy


# --------------------------------------------------
# LOAD SPACY ENGLISH MODEL
# --------------------------------------------------

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise RuntimeError(
        "spaCy English model is missing. "
        "Run: python -m spacy download en_core_web_sm"
    )


# --------------------------------------------------
# RAILWAY-SPECIFIC PATTERNS
# --------------------------------------------------

TRAIN_NUMBER_PATTERN = re.compile(
    r"\b(?:train\s*(?:number|no\.?|#)\s*)?(\d{5})\b",
    re.IGNORECASE
)

COACH_NUMBER_PATTERN = re.compile(
    r"\b(GS|GEN|S|B|A|H|D|C|M)\s*-?\s*(\d{1,2})\b",
    re.IGNORECASE
)

STATION_PATTERN = re.compile(
    r"\b(?:at|near|in|outside|from|to)\s+"
    r"([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})"
    r"\s+(?:railway\s+)?station\b",
    re.IGNORECASE
)

# Generic phrases that must not be treated as station names.
INVALID_STATION_NAMES = {
    "the next",
    "next",
    "the nearest",
    "nearest",
    "the nearby",
    "nearby",
    "the same",
    "same",
    "the local",
    "local",
    "the railway",
    "railway"
}

# Recognize actual clock times, not durations such as "two hours".
CLOCK_TIME_PATTERN = re.compile(
    r"\b(?:"
    r"(?:0?[1-9]|1[0-2]):[0-5]\d\s*(?:AM|PM)"
    r"|(?:0?[1-9]|1[0-2])\s*(?:AM|PM)"
    r"|(?:[01]?\d|2[0-3]):[0-5]\d"
    r"|noon|midnight"
    r")\b",
    re.IGNORECASE
)


# --------------------------------------------------
# REMOVE DUPLICATE VALUES
# --------------------------------------------------

def remove_duplicates(items):

    result = []
    seen = set()

    for item in items:
        value = item.strip()

        if value and value.lower() not in seen:
            result.append(value)
            seen.add(value.lower())

    return result


# --------------------------------------------------
# VALIDATE STATION NAMES
# --------------------------------------------------

def is_valid_station_name(station_name):

    station_name = station_name.strip()
    normalized_name = station_name.lower()

    if not station_name:
        return False

    if normalized_name in INVALID_STATION_NAMES:
        return False

    # Reject names beginning with generic words.
    invalid_first_words = {
        "the", "next", "nearest", "nearby",
        "same", "local", "railway"
    }

    first_word = normalized_name.split()[0]

    if first_word in invalid_first_words:
        return False

    return True


# --------------------------------------------------
# ENTITY EXTRACTION
# --------------------------------------------------

def extract_entities(complaint_text):

    if not isinstance(complaint_text, str) or not complaint_text.strip():

        return {
            "train_number": [],
            "coach_number": [],
            "station": [],
            "dates": [],
            "times": [],
            "named_entities": []
        }

    doc = nlp(complaint_text)

    # 1. TRAIN NUMBERS

    train_numbers = TRAIN_NUMBER_PATTERN.findall(complaint_text)

    # 2. COACH NUMBERS

    coach_matches = COACH_NUMBER_PATTERN.findall(complaint_text)

    coach_numbers = [
        f"{prefix.upper()}{number}"
        for prefix, number in coach_matches
    ]

    # 3. STATION NAMES

    station_matches = STATION_PATTERN.findall(complaint_text)

    stations = [
        station
        for station in station_matches
        if is_valid_station_name(station)
    ]

    # 4. SPACY NAMED ENTITIES

    dates = []
    times = []
    named_entities = []

    for entity in doc.ents:

        entity_value = entity.text.strip()

        if not entity_value:
            continue

        # Exclude five-digit train numbers from dates.
        if entity.label_ == "DATE":

            if re.fullmatch(r"\d{5}", entity_value):
                continue

            dates.append(entity_value)

        # Only retain actual clock times.
        elif entity.label_ == "TIME":

            if CLOCK_TIME_PATTERN.search(entity_value):
                times.append(entity_value)

        # Extract locations and facilities.
        elif entity.label_ in ["GPE", "LOC", "FAC"]:

            named_entities.append({
                "text": entity_value,
                "label": entity.label_
            })

    # 5. REMOVE DUPLICATES

    train_numbers = remove_duplicates(train_numbers)
    coach_numbers = remove_duplicates(coach_numbers)
    stations = remove_duplicates(stations)
    dates = remove_duplicates(dates)
    times = remove_duplicates(times)

    # 6. REMOVE DUPLICATE NAMED ENTITIES

    unique_entities = []
    seen_entities = set()

    for entity in named_entities:

        key = (
            entity["text"].lower(),
            entity["label"]
        )

        if key not in seen_entities:

            unique_entities.append(entity)
            seen_entities.add(key)

    # 7. RETURN RESULTS

    return {
        "train_number": train_numbers,
        "coach_number": coach_numbers,
        "station": stations,
        "dates": dates,
        "times": times,
        "named_entities": unique_entities
    }


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    test_complaints = [

        (
            "The AC is not working in coach B2 of train 12301 "
            "near New Delhi station on 10 December 2026."
        ),

        (
            "There is a water problem in coach S1 of train 12627 "
            "at Chennai Central station."
        ),

        (
            "A passenger needs medical assistance at 10:30 AM "
            "near Mumbai station."
        ),

        (
            "The train number 12951 has a damaged coach A1."
        ),

        (
            "The train is delayed by two hours."
        ),

        (
            "A passenger needs immediate medical assistance "
            "at the next station."
        ),

        (
            "A passenger reported a problem near the nearest station."
        )
    ]

    print("\nRAILWAY ENTITY EXTRACTION TEST")
    print("=" * 60)

    for index, complaint in enumerate(test_complaints, start=1):

        print(f"\nTEST CASE {index}")
        print("-" * 60)

        print("Complaint:", complaint)

        result = extract_entities(complaint)

        print("Train Numbers:", result["train_number"])
        print("Coach Numbers:", result["coach_number"])
        print("Stations:", result["station"])
        print("Dates:", result["dates"])
        print("Times:", result["times"])
        print("Other Named Entities:", result["named_entities"])

    print("\n" + "=" * 60)
    print("ENTITY EXTRACTION TEST COMPLETED!")
