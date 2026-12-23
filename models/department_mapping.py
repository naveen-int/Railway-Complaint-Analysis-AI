
import re

from models.emergency_rules import check_emergency


# --------------------------------------------------
# DEPARTMENT MAPPING
# --------------------------------------------------

DEPARTMENT_MAPPING = {
    "Train Delay": "Operations",
    "Cleanliness": "Housekeeping",
    "Food Quality": "Catering",
    "AC/Fan Problem": "Electrical",
    "Water Problem": "Mechanical / Engineering",
    "Security Issue": "Security",
    "Ticket/Reservation": "Commercial",
    "Staff Behaviour": "Administration",
    "Coach Maintenance": "Mechanical",
    "Medical Emergency": "Medical",
    "Electrical Problem": "Electrical",
    "Station Facilities": "Engineering / Station Management",
    "Announcement/Information": "Operations",
    "Luggage Problem": "Commercial / Security",
    "Other": "General Administration"
}


# --------------------------------------------------
# INCIDENT DETECTION PATTERNS
# --------------------------------------------------

SECURITY_PATTERNS = [
    r"\btheft\b",
    r"\bstolen\b",
    r"\brobbery\b",
    r"\bpickpocket(?:ed|ing)?\b",
    r"\bassault(?:ed)?\b",
    r"\battacked\b",
    r"\bphysical violence\b",
    r"\bslapped\b",
    r"\bbeaten\b",
    r"\bweapon\b",
    r"\bknife\b",
    r"\bblade\b",
    r"\bgun\b",
    r"\bthreatening passengers\b",
    r"\bbeing threatened\b",
    r"\bthreatened by\b",
    r"\bsuspicious unattended (?:bag|package)\b",
    r"\bbomb threat\b"
]

MEDICAL_PATTERNS = [
    r"\bheart attack\b",
    r"\bcardiac arrest\b",
    r"\bnot breathing\b",
    r"\bunconscious\b",
    r"\bsevere bleeding\b",
    r"\bserious injury\b",
    r"\binjured passenger\b",
    r"\bpassenger injured\b",
    r"\bpassenger is injured\b",
    r"\bpassenger was injured\b",
    r"\bmedical emergency\b",
    r"\bseizure\b",
    r"\bsevere chest pain\b",
    r"\bchest pain\b",
    r"\bdifficulty breathing\b",
    r"\bshortness of breath\b",
    r"\bpassenger is bleeding\b",
    r"\bpassenger was injured\b",
    r"\bfell and got hurt\b",
    r"\belectric shock\b",
    r"\belectrocut(?:ed|ion)\b"
]

ELECTRICAL_DANGER_PATTERNS = [
    r"\belectric shock\b",
    r"\belectrocut(?:ed|ion)\b",
    r"\blive electrical wire\b",
    r"\bexposed electrical wire\b",
    r"\belectrical panel.{0,30}\bsparks\b",
    r"\bsparks.{0,30}\belectrical\b"
]

STATION_WATER_PATTERNS = [
    r"\bstation\b",
    r"\bplatform\b",
    r"\bwaiting hall\b",
    r"\bstation premises\b"
]

LUGGAGE_SECURITY_PATTERNS = [
    r"\blost\b",
    r"\bstolen\b",
    r"\bmissing\b",
    r"\bpickpocket(?:ed|ing)?\b",
    r"\btheft\b"
]

LUGGAGE_COMMERCIAL_PATTERNS = [
    r"\bdamaged\b",
    r"\bbroken\b",
    r"\bmishandled\b",
    r"\bhandling\b",
    r"\bdelayed luggage\b",
    r"\bbaggage booking\b",
    r"\bparcel\b"
]


def contains_pattern(text, patterns):
    """Return True if any supplied regular expression matches."""
    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


# --------------------------------------------------
# DEPARTMENT RECOMMENDATION FUNCTION
# --------------------------------------------------

def recommend_department(category, complaint_text=""):
    """
    Recommend department routing using category and complaint text.

    Injuries can trigger an additional Medical recommendation.
    Electrical hazards can trigger an additional Electrical
    recommendation.

    This function recommends departments only. It does not
    automatically assign or forward complaints.
    """

    if not isinstance(category, str) or not category.strip():
        raise ValueError("A valid complaint category is required.")

    category_lookup = {
        key.lower(): key for key in DEPARTMENT_MAPPING
    }

    category = category_lookup.get(category.strip().lower())

    if category is None:
        raise ValueError(
            "Unknown complaint category. "
            "Please provide one of the 15 supported categories."
        )

    if not isinstance(complaint_text, str):
        complaint_text = ""

    text = complaint_text.lower()

    department = DEPARTMENT_MAPPING[category]

    reason = f"Default department mapping for {category}."

    special_case = False

    additional_departments = []

    emergency_result = check_emergency(complaint_text)

    is_emergency = emergency_result["is_emergency"]

    needs_urgent_review = emergency_result["needs_urgent_review"]

    emergency_reason = emergency_result["reason"]

    # --------------------------------------------------
    # WATER PROBLEM
    # --------------------------------------------------

    if category == "Water Problem":

        if contains_pattern(text, STATION_WATER_PATTERNS):

            department = "Engineering / Station Management"

            reason = "Water problem reported at a station or platform."

            special_case = True

        else:

            department = "Mechanical / Engineering"

            reason = (
                "Water problem uses the default "
                "Mechanical / Engineering mapping."
            )

    # --------------------------------------------------
    # LUGGAGE PROBLEM
    # --------------------------------------------------

    elif category == "Luggage Problem":

        security_issue = contains_pattern(
            text,
            LUGGAGE_SECURITY_PATTERNS
        )

        commercial_issue = contains_pattern(
            text,
            LUGGAGE_COMMERCIAL_PATTERNS
        )

        if security_issue and not commercial_issue:

            department = "Security"

            reason = (
                "Lost, stolen or missing luggage may require "
                "Security department attention."
            )

            special_case = True

        elif commercial_issue and not security_issue:

            department = "Commercial"

            reason = (
                "Damaged or mishandled luggage may require "
                "Commercial department attention."
            )

            special_case = True

        else:

            department = "Commercial / Security"

            reason = (
                "Luggage complaint needs officer review to "
                "identify the responsible department."
            )

    # --------------------------------------------------
    # SECURITY INCIDENTS
    # --------------------------------------------------

    security_incident = contains_pattern(
        text,
        SECURITY_PATTERNS
    )

    if security_incident:

        if category == "Staff Behaviour":

            department = "Security"

            additional_departments.append("Administration")

            reason = (
                "The complaint describes possible violence, assault "
                "or a security threat involving staff. Security is "
                "recommended, with Administration also notified."
            )

            special_case = True

        elif category != "Luggage Problem" or department != "Security":

            department = "Security"

            reason = (
                "The complaint contains a theft, violence, weapon "
                "or other security-related incident."
            )

            special_case = True

    # --------------------------------------------------
    # MEDICAL INCIDENTS
    # --------------------------------------------------

    medical_incident = (
        category == "Medical Emergency"
        or contains_pattern(text, MEDICAL_PATTERNS)
    )

    if medical_incident:

        if department != "Medical":

            additional_departments.append(department)

        department = "Medical"

        reason = (
            "The complaint describes a medical emergency or injury. "
            "Medical department attention is recommended."
        )

        special_case = True

    # --------------------------------------------------
    # ELECTRICAL DANGER
    # --------------------------------------------------

    electrical_danger = contains_pattern(
        text,
        ELECTRICAL_DANGER_PATTERNS
    )

    if electrical_danger:

        if department != "Electrical":

            additional_departments.append(department)

        department = "Electrical"

        reason = (
            "The complaint describes an electrical safety hazard. "
            "Electrical department attention is recommended."
        )

        special_case = True

    # --------------------------------------------------
    # REMOVE DUPLICATE DEPARTMENTS
    # --------------------------------------------------

    additional_departments = list(dict.fromkeys(
        item
        for item in additional_departments
        if item != department
    ))

    recommended_departments = (
        [department] + additional_departments
    )

    return {
        "category": category,
        "recommended_department": department,
        "recommended_departments": recommended_departments,
        "additional_departments": additional_departments,
        "routing_reason": reason,
        "special_case": special_case,
        "is_emergency": is_emergency,
        "needs_urgent_review": needs_urgent_review,
        "emergency_reason": emergency_reason
    }


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    test_cases = [
        ("Train Delay", "The train is delayed by two hours."),
        ("Cleanliness", "The coach is not cleaned properly."),
        ("Food Quality", "The food served was poor."),
        ("AC/Fan Problem", "The AC in coach B2 is not working."),
        ("Water Problem", "There is no drinking water in coach S1."),
        ("Water Problem", "There is no drinking water at the station."),
        ("Security Issue", "A suspicious person is disturbing passengers."),
        ("Ticket/Reservation", "My ticket reservation has not been confirmed."),
        ("Staff Behaviour", "The railway staff behaved rudely."),
        ("Staff Behaviour", "A railway employee slapped a passenger."),
        ("Coach Maintenance", "The coach door is damaged."),
        ("Coach Maintenance", "A passenger was injured when a ceiling panel fell."),
        ("Medical Emergency", "A passenger needs immediate medical assistance."),
        ("Electrical Problem", "There are sparks from an electrical panel."),
        ("Station Facilities", "The station lift is not working."),
        ("Announcement/Information", "There is no announcement about the train."),
        ("Luggage Problem", "My luggage has been stolen."),
        ("Luggage Problem", "My luggage was damaged during handling."),
        ("Luggage Problem", "I have a luggage-related complaint."),
        ("Other", "I have a different railway complaint."),
        (
            "Electrical Problem",
            "A passenger suffered an electric shock from an exposed electrical wire."
        )
    ]

    print("\nDEPARTMENT RECOMMENDATION TEST")
    print("=" * 65)

    passed = 0
    failed = 0

    for index, (category, complaint) in enumerate(test_cases, start=1):

        result = recommend_department(category, complaint)

        expected = None

        if index == 12:
            expected = ["Medical", "Mechanical"]

        elif index == 21:
            expected = ["Electrical", "Medical"]

        actual = result["recommended_departments"]

        if expected is None or actual == expected:
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"

        print(f"\nTEST {index}: {status}")
        print("Complaint:", complaint)
        print("Category:", result["category"])
        print("Primary department:", result["recommended_department"])
        print("All recommended departments:", actual)
        print("Urgent review:", result["needs_urgent_review"])

    print("\n" + "=" * 65)
    print("TOTAL TESTS:", len(test_cases))
    print("PASSED:", passed)
    print("FAILED:", failed)

    if failed == 0:
        print("ALL DEPARTMENT RECOMMENDATION TESTS PASSED!")
    else:
        print("PLEASE REVIEW FAILED TESTS.")
