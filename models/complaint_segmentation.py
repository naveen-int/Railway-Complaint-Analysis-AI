
"""
Railway Complaint Segmentation Module
-------------------------------------
Identifies likely railway complaint candidates in PDF/OCR text.

Features:
- Supports explicitly numbered complaint records.
- Supports paragraph-based complaint detection.
- Filters unrelated content such as identity cards, addresses,
  educational notes, headings and contact information.
- Preserves page numbers.
- Keeps multi-sentence complaint paragraphs together.
- Marks every detected candidate for officer review.

Important:
This is a rule-based candidate detector, not a final decision-maker.
All candidates must be reviewed by an officer.
"""

import re


PAGE_MARKER_PATTERN = re.compile(
    r"---\s*Page\s+(\d+)\s*\([^)]*\)\s*---",
    re.IGNORECASE
)

UNREADABLE_MARKER = "[No readable text found on this page.]"


EXPLICIT_HEADING_PATTERN = re.compile(
    r"^\s*(?:"
    r"Complaint\s*(?:(?:No|Number|ID)\.?\s*)?[:#-]?\s*\d+"
    r"|Grievance\s*(?:(?:No|Number|ID)\.?\s*)?[:#-]?\s*\d+"
    r"|Case\s*(?:(?:No|Number|ID)\.?\s*)?[:#-]?\s*\d+"
    r")\s*:?\s*$",
    re.IGNORECASE
)

NUMBERED_HEADING_PATTERN = re.compile(
    r"^\s*(?:Complaint\s*)?\d+\s*[.):\-]\s*$",
    re.IGNORECASE
)


# Words and phrases indicating a railway-related subject.
RAILWAY_CONTEXT_PATTERN = re.compile(
    r"\b(?:"
    r"railway|railways|train|trains|coach|coaches|compartment|"
    r"berth|seat|platform|station|rail|passenger|passengers|"
    r"ticket|reservation|pnr|locomotive|luggage|"
    r"ac|air conditioner|fan|toilet|washroom|"
    r"drinking water|water tap|water facility|"
    r"pantry|food|catering|railmadad|"
    r"tt[e]?|ttr|rpf|railway police"
    r")\b",
    re.IGNORECASE
)


# Words and phrases indicating a problem or complaint.
PROBLEM_PATTERN = re.compile(
    r"\b(?:"
    r"not working|does not work|doesn't work|stopped working|"
    r"broken|damaged|defective|faulty|"
    r"not functioning|malfunction|"
    r"unavailable|not available|"
    r"not clean|dirty|unclean|filthy|"
    r"overflowing|blocked|clogged|"
    r"leaking|leakage|"
    r"no water|water shortage|"
    r"no electricity|power failure|"
    r"not cooling|not cooling properly|"
    r"too hot|too cold|"
    r"delayed|delay|late running|running late|"
    r"cancelled|canceled|"
    r"missed|rescheduled|"
    r"overcrowded|overcrowding|"
    r"rude|misbehaved|misbehavior|misconduct|"
    r"harassment|abuse|"
    r"theft|stolen|missing|lost luggage|"
    r"unsafe|dangerous|"
    r"emergency|injured|injury|"
    r"medical|chest pain|breathing difficulty|"
    r"poor quality|spoiled|rotten|"
    r"wrong charge|overcharged|refund not|"
    r"complaint|problem|issue|inconvenience|"
    r"not provided|not supplied|"
    r"unhygienic|insufficient|"
    r"no announcement|announcement missing|"
    r"information not available"
    r")\b",
    re.IGNORECASE
)


# Specific railway-related subjects that can indicate a complaint.
RAILWAY_PROBLEM_SUBJECT_PATTERN = re.compile(
    r"\b(?:"
    r"ac|air conditioner|fan|toilet|washroom|"
    r"drinking water|water tap|water facility|"
    r"coach|berth|seat|ticket|reservation|pnr|"
    r"train|platform|station|pantry|food|"
    r"luggage|announcement|railway staff|"
    r"tt[e]?|ttr|rpf"
    r")\b",
    re.IGNORECASE
)


# Clearly irrelevant content indicators.
IRRELEVANT_PATTERN = re.compile(
    r"\b(?:"
    r"date of birth|d\.?o\.?b|"
    r"date of joining|d\.?o\.?j|"
    r"identity card|"
    r"engineering college|"
    r"department\s*:\s*b\.?e|"
    r"batch\s*:\s*\d{4}|"
    r"website\s*:|"
    r"toll free|"
    r"anti ragging|"
    r"anna university|"
    r"approved by aicte|"
    r"nba accredited|"
    r"naac accredited|"
    r"iso certified|"
    r"foundations of ai|"
    r"artificial intelligence|"
    r"machine learning|"
    r"what is ai|"
    r"types of ai|"
    r"how ai works|"
    r"simple diagram|"
    r"this talk covers|"
    r"core abilities|"
    r"definition"
    r")\b",
    re.IGNORECASE
)


def clean_text(text):
    """Clean extracted text while preserving meaningful line breaks."""
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_into_pages(extracted_text):
    """Split extracted text using the page markers from the upload route."""
    if not extracted_text:
        return []

    matches = list(PAGE_MARKER_PATTERN.finditer(extracted_text))

    if not matches:
        return [{
            "page_number": 1,
            "text": clean_text(extracted_text)
        }]

    pages = []

    for index, match in enumerate(matches):
        start = match.end()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(extracted_text)
        )

        pages.append({
            "page_number": int(match.group(1)),
            "text": clean_text(extracted_text[start:end])
        })

    return pages


def _is_explicit_heading(line):
    """Check whether a line is a numbered complaint heading."""
    return bool(
        EXPLICIT_HEADING_PATTERN.match(line.strip())
        or NUMBERED_HEADING_PATTERN.match(line.strip())
    )


def is_likely_railway_complaint(text):
    """
    Decide whether a text block looks like a genuine railway complaint.

    A candidate must contain:
    1. A problem/complaint indicator.
    2. A railway-related context or a specific railway problem subject.

    Clearly unrelated document content is rejected first.
    """
    text = clean_text(text)

    if len(text) < 20:
        return False

    if IRRELEVANT_PATTERN.search(text):
        return False

    has_problem = bool(PROBLEM_PATTERN.search(text))

    has_railway_context = bool(
        RAILWAY_CONTEXT_PATTERN.search(text)
    )

    has_railway_subject = bool(
        RAILWAY_PROBLEM_SUBJECT_PATTERN.search(text)
    )

    return (
        has_problem
        and (has_railway_context or has_railway_subject)
    )


def split_explicit_records(page_text):
    """
    Split a page at explicit complaint headings.

    Only records that pass the complaint relevance check are returned.
    """
    lines = page_text.splitlines()
    heading_positions = []

    for index, line in enumerate(lines):
        if _is_explicit_heading(line):
            heading_positions.append(index)

    if not heading_positions:
        return []

    records = []

    for index, heading_position in enumerate(heading_positions):
        start = heading_position
        end = (
            heading_positions[index + 1]
            if index + 1 < len(heading_positions)
            else len(lines)
        )

        record_text = clean_text(
            "\n".join(lines[start:end])
        )

        if is_likely_railway_complaint(record_text):
            records.append({
                "text": record_text,
                "method": "explicit_marker",
                "confidence": "High"
            })

    return records


def split_paragraph_candidates(page_text):
    """
    Split at blank-line boundaries and retain only likely complaints.

    Multiple sentences inside one paragraph remain together.
    """
    paragraphs = re.split(r"\n\s*\n", page_text)

    candidates = []

    for paragraph in paragraphs:
        paragraph = clean_text(paragraph)

        if is_likely_railway_complaint(paragraph):
            candidates.append({
                "text": paragraph,
                "method": "paragraph_candidate",
                "confidence": "Low"
            })

    return candidates


def segment_complaints(extracted_text):
    """
    Identify likely railway complaint candidates from extracted PDF text.
    Every returned candidate requires officer review.
    """
    pages = split_into_pages(extracted_text)
    complaints = []

    for page in pages:
        page_number = page["page_number"]
        page_text = page["text"]

        if not page_text:
            continue

        page_text = page_text.replace(
            UNREADABLE_MARKER, ""
        ).strip()

        if not page_text:
            continue

        records = split_explicit_records(page_text)

        if not records:
            records = split_paragraph_candidates(page_text)

        for record in records:
            complaints.append({
                "candidate_number": len(complaints) + 1,
                "page_number": page_number,
                "text": record["text"],
                "method": record["method"],
                "confidence": record["confidence"],
                "review_required": True
            })

    return {
        "total_candidates": len(complaints),
        "complaints": complaints
    }


def print_test_results(title, result):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print("Total candidates:", result["total_candidates"])

    for candidate in result["complaints"]:
        print("\nCandidate:", candidate["candidate_number"])
        print("Page:", candidate["page_number"])
        print("Method:", candidate["method"])
        print("Confidence:", candidate["confidence"])
        print("Officer review required:", candidate["review_required"])
        print("Text:", candidate["text"])



if __name__ == "__main__":

    # Test 1: Fictional explicitly numbered railway complaints.
    explicit_sample = """
--- Page 1 (Text Extraction) ---
Complaint 1:
The air conditioner in coach A3 of train 45678 is not working.

Complaint 2:
The drinking water facility at platform 4 of Greenfield Station
is unavailable.

--- Page 2 (Text Extraction) ---
Complaint ID: 205
Train Number: 45678
Coach Number: C2
Complaint Description: The toilet is not clean and requires immediate attention.
"""

    explicit_result = segment_complaints(explicit_sample)
    print_test_results(
        "EXPLICIT COMPLAINT SEGMENTATION TEST",
        explicit_result
    )

    # Test 2: Fictional multi-sentence paragraph complaints.
    paragraph_sample = """
--- Page 1 (Text Extraction) ---
I am travelling in coach D4 of train 56789.
The fan is not working and the coach is very hot.
Passengers are uncomfortable during the journey.

The drinking water tap near the washbasin in coach B2
is not working. Passengers cannot get drinking water.

--- Page 2 (Text Extraction) ---
The toilet in coach S3 is dirty and needs immediate cleaning.
"""

    paragraph_result = segment_complaints(paragraph_sample)
    print_test_results(
        "PARAGRAPH-BASED COMPLAINT TEST",
        paragraph_result
    )

    # Test 3: Fictional irrelevant document content.
    irrelevant_sample = """
--- Page 1 (OCR) ---
FICTIONAL STUDENT IDENTITY CARD

Name: ARUN K
Date of Birth: 12-05-2004
Department: Computer Science
College: Sunrise Technical Institute
Student Number: STU-90021

--- Page 2 (OCR) ---
SUNRISE TECHNICAL INSTITUTE

Department of Computer Science
Academic Batch: 2023 - 2027

Website: www.example.edu

--- Page 3 (Text Extraction) ---
INTRODUCTION TO ARTIFICIAL INTELLIGENCE

Artificial Intelligence enables machines to perform
tasks that normally require human intelligence.

--- Page 4 (Text Extraction) ---
MACHINE LEARNING OVERVIEW

Machine Learning uses data to identify patterns.
It is used in recommendation systems and prediction.
"""

    irrelevant_result = segment_complaints(irrelevant_sample)
    print_test_results(
        "IRRELEVANT DOCUMENT FILTER TEST",
        irrelevant_result
    )

    print("\n" + "=" * 60)
    print("ALL SEGMENTATION TESTS COMPLETED")
    print("=" * 60)
