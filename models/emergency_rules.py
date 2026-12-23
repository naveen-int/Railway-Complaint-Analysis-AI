
"""
Emergency safety rules for railway complaints.

Identifies confirmed and possible emergencies.
Confirmed emergencies receive Critical priority.
Possible emergencies are flagged for urgent human review.
"""

import re


# --------------------------------------------------
# CONFIRMED EMERGENCY PATTERNS
# --------------------------------------------------

CRITICAL_PATTERNS = [

    # Medical emergencies
    r"\bheart attack\b",
    r"\bcardiac arrest\b",
    r"\bnot breathing\b",
    r"\bunconscious\b",
    r"\bsevere bleeding\b",
    r"\bserious injury\b",
    r"\bmedical emergency\b",
    r"\bseizure\b",
    r"\bsevere chest pain\b",
    r"\bdifficulty breathing\b",
    r"\bshortness of breath\b",

    # Fire and smoke
    r"\bfire\b",
    r"\bcoach is burning\b",
    r"\bsmoke inside\b",
    r"\bsmoke in the coach\b",

    # Serious violence and weapon threats
    r"\bstabbed\b",
    r"\bstabbing\b",
    r"\bstab wound\b",
    r"\bstab attack\b",
    r"\bknife attack\b",
    r"\battacked with a knife\b",
    r"\battacked with a blade\b",
    r"\bphysical assault\b",
    r"\bpassenger attacked\b",
    r"\bviolent attack\b",
    r"\barmed person\b",
    r"\bweapon threat\b",
    r"\b(?:waving|brandishing)\s+(?:a\s+)?(?:knife|blade|gun|weapon)\b",
    r"\bthreatening.*\bwith a (?:knife|blade|gun|weapon)\b",
    r"\b(?:knife|blade|gun|weapon)\b.*\bthreatening\b",

    # Electrical and mechanical danger
    r"\belectric shock\b",
    r"\blive electrical wire\b",
    r"\bcoach derailment\b",
    r"\btrain derailment\b",
]


# --------------------------------------------------
# URGENT HUMAN REVIEW PATTERNS
# --------------------------------------------------

URGENT_REVIEW_PATTERNS = [

    # Medical symptoms and injuries
    r"\bchest pain\b",
    r"\binjured passenger\b",
    r"\bpassenger injured\b",
    r"\bpassenger is injured\b",
    r"\bpassenger was injured\b",
    r"\binjured\b",
    r"\bwounded\b",
    r"\bfell and got hurt\b",

    # Possible physical threats and passenger safety concerns
    r"\bthreatening passengers\b",
    r"\bthreatening a passenger\b",
    r"\bthreatened to attack\b",
    r"\bbeing threatened\b",
    r"\bthreatened by\b",
    r"\bthreatening (?:someone|another person|a person)\b",
    r"\bafraid for (?:their|his|her) safety\b",
    r"\brequests? (?:railway )?police assistance\b",
    r"\basks? for (?:railway )?police assistance\b",
    r"\bcarrying a knife\b",
    r"\bcarrying a blade\b",
    r"\bwaving a knife\b",
    r"\bwaving a blade\b",
    r"\bbrandishing\b",

    # Suspicious objects
    r"\bsuspicious unattended bag\b",
    r"\bunattended suspicious baggage\b",
    r"\bsuspicious package\b",
    r"\bexplosive\b",
    r"\bbomb threat\b",

    # Possible fire or electrical hazards
    r"\bburning smell\b",
    r"\bsparks from\b",
    r"\bexposed electrical wire\b",
    r"\bloose ceiling panel\b",
    r"\bfalling ceiling panel\b",
]


# --------------------------------------------------
# NEGATION AND UNCERTAINTY
# --------------------------------------------------

NEGATION_PATTERNS = [
    r"\bno\b",
    r"\bnot\b",
    r"\bnever\b",
    r"\bwithout\b",
    r"\bwasn't\b",
    r"\bwas not\b",
    r"\bisn't\b",
    r"\bis not\b",
    r"\bhasn't\b",
    r"\bhas not\b",
    r"\bdidn't\b",
    r"\bdid not\b",
    r"\bfalse alarm\b",
    r"\bruled out\b",
]

UNCERTAINTY_PATTERNS = [
    r"\bmaybe\b",
    r"\bperhaps\b",
    r"\bmight\b",
    r"\bmay be\b",
    r"\bpossibly\b",
    r"\bnot sure\b",
    r"\bi think\b",
    r"\bi suspect\b",
    r"\bappears to be\b",
    r"\bseems to be\b",
]


def get_preceding_clause(complaint, match_start):
    """
    Get the text before a matched keyword within its
    current sentence or clause.
    """

    preceding_text = complaint[:match_start]

    boundaries = [
        preceding_text.rfind("."),
        preceding_text.rfind("!"),
        preceding_text.rfind("?"),
        preceding_text.rfind(";"),
        preceding_text.rfind(","),
        preceding_text.rfind("\n"),
    ]

    last_boundary = max(boundaries)

    return preceding_text[last_boundary + 1:].strip()


def is_negated(complaint, match_start):
    """
    Check whether an emergency indicator is negated.

    Only considers negation close to the matched keyword.
    """

    preceding_clause = get_preceding_clause(
        complaint,
        match_start
    )

    words = preceding_clause.split()
    preceding_words = " ".join(words[-5:])

    for pattern in NEGATION_PATTERNS:

        if re.search(
            pattern + r"(?:\s+\w+){0,4}\s*$",
            preceding_words
        ):
            return True

    return False


def is_uncertain(complaint, match_start):
    """
    Check whether the emergency indicator is uncertain.
    """

    preceding_clause = get_preceding_clause(
        complaint,
        match_start
    )

    words = preceding_clause.split()
    preceding_words = " ".join(words[-5:])

    return any(
        re.search(
            pattern + r"(?:\s+\w+){0,4}\s*$",
            preceding_words
        )
        for pattern in UNCERTAINTY_PATTERNS
    )


def check_emergency(text):
    """
    Identify confirmed and possible emergency complaints.

    Return structure remains compatible with
    priority_prediction.py.
    """

    if not isinstance(text, str) or not text.strip():

        return {
            "is_emergency": False,
            "priority_override": None,
            "needs_urgent_review": False,
            "reason": "Empty or invalid complaint text."
        }

    complaint = text.lower()

    possible_emergency = None

    # --------------------------------------------------
    # CHECK CONFIRMED EMERGENCY INDICATORS
    # --------------------------------------------------

    for pattern in CRITICAL_PATTERNS:

        for match in re.finditer(pattern, complaint):

            if is_negated(complaint, match.start()):
                continue

            if is_uncertain(complaint, match.start()):
                possible_emergency = pattern
                continue

            return {
                "is_emergency": True,
                "priority_override": "Critical",
                "needs_urgent_review": True,
                "reason": (
                    "Confirmed high-risk indicator detected: "
                    + pattern
                )
            }

    # --------------------------------------------------
    # CHECK POSSIBLE EMERGENCIES
    # --------------------------------------------------

    for pattern in URGENT_REVIEW_PATTERNS:

        for match in re.finditer(pattern, complaint):

            if is_negated(complaint, match.start()):
                continue

            if is_uncertain(complaint, match.start()):
                possible_emergency = pattern
                continue

            possible_emergency = pattern

    if possible_emergency:

        return {
            "is_emergency": False,
            "priority_override": None,
            "needs_urgent_review": True,
            "reason": (
                "Possible medical or safety incident detected. "
                "Urgent human review required. Indicator: "
                + possible_emergency
            )
        }

    # --------------------------------------------------
    # NO EMERGENCY DETECTED
    # --------------------------------------------------

    return {
        "is_emergency": False,
        "priority_override": None,
        "needs_urgent_review": False,
        "reason": None
    }


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    test_cases = [

        # Confirmed emergencies
        ("Heart attack", "A passenger is suffering from a heart attack.", True, True),
        ("Fire", "There is a fire inside coach B2.", True, True),
        ("Electric shock", "A passenger has received an electric shock.", True, True),
        ("Stabbing", "A passenger has been stabbed.", True, True),
        ("Knife attack", "A passenger was attacked with a knife.", True, True),
        ("Severe bleeding", "A passenger is suffering from severe bleeding.", True, True),
        ("Weapon waved at passengers", "A man is waving a blade and threatening passengers.", True, True),

        # Urgent human review
        ("Chest pain", "A passenger is experiencing chest pain.", False, True),
        ("Passenger injury", "A passenger was injured when a ceiling panel fell.", False, True),
        ("General passenger threat", "A passenger is being threatened by an unknown person inside coach S2.", False, True),
        ("Passenger safety concern", "The passenger is afraid for their safety and urgently requests railway police assistance.", False, True),
        ("Suspicious bag", "A suspicious unattended bag was found in the coach.", False, True),
        ("Uncertain fire", "There might be a fire inside the coach.", False, True),

        # Negation and normal complaints
        ("No fire", "There is no fire inside coach B2.", False, False),
        ("No heart attack", "The passenger did not suffer a heart attack.", False, False),
        ("False alarm", "There is a false alarm about a fire.", False, False),
        ("Food complaint", "The food quality is very poor.", False, False),
        ("Train delay", "The train is delayed by two hours.", False, False),
        ("Theft", "My laptop bag was stolen from the berth.", False, False),
        ("Rude staff", "The security guard was rude and spoke impolitely.", False, False),
    ]

    print("\nRAILWAY EMERGENCY RULE TEST")
    print("=" * 65)

    passed = 0
    failed = 0

    for name, complaint, expected_emergency, expected_review in test_cases:

        result = check_emergency(complaint)

        actual_emergency = result["is_emergency"]
        actual_review = result["needs_urgent_review"]

        test_passed = (
            actual_emergency == expected_emergency
            and actual_review == expected_review
        )

        if test_passed:
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"

        print(f"\nTest: {name}")
        print("Complaint:", complaint)
        print("Emergency:", actual_emergency)
        print("Urgent review:", actual_review)
        print("Expected emergency:", expected_emergency)
        print("Expected review:", expected_review)
        print("Result:", status)

        if not test_passed:
            print("Reason:", result["reason"])

    print("\n" + "=" * 65)
    print("TOTAL TESTS:", len(test_cases))
    print("PASSED:", passed)
    print("FAILED:", failed)

    if failed == 0:
        print("ALL EMERGENCY RULE TESTS PASSED!")
    else:
        print("SOME TESTS FAILED. REVIEW THE RESULTS.")
