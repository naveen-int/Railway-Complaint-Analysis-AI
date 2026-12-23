
import json
import re
import sqlite3
from io import BytesIO
from datetime import datetime, timedelta
from functools import wraps

import joblib
import pymupdf
import pytesseract

from PIL import Image

from flask import (
    Flask,
    jsonify,
    request,
    render_template,
    redirect,
    url_for,
    session,
    flash
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

import config

from models.priority_prediction import predict_priority
from models.department_mapping import recommend_department
from models.duplicate_detection import detect_duplicate_complaints
from models.entity_extraction import extract_entities
from models.sentiment_analysis import analyze_sentiment
from models.summarization import summarize_complaint
from models.complaint_segmentation import segment_complaints


# --------------------------------------------------
# TESSERACT OCR CONFIGURATION
# --------------------------------------------------

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# --------------------------------------------------
# FLASK APPLICATION
# --------------------------------------------------

app = Flask(__name__)
app.config.from_object(config)

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024
)


# --------------------------------------------------
# LOAD CATEGORY CLASSIFICATION MODEL
# --------------------------------------------------

if not config.CATEGORY_MODEL_PATH.exists():
    raise FileNotFoundError(
        "Category classifier not found. "
        "Check the configured model path."
    )

category_model = joblib.load(config.CATEGORY_MODEL_PATH)

print("Category classification model loaded successfully!")


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_database_connection():

    connection = sqlite3.connect(
        config.DATABASE_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    return connection


# --------------------------------------------------
# DATABASE INITIALIZATION AND MIGRATION
# --------------------------------------------------

def initialize_database():

    connection = get_database_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_text TEXT NOT NULL,
            category TEXT NOT NULL,
            predicted_priority TEXT,
            final_priority TEXT,
            is_emergency INTEGER DEFAULT 0,
            needs_urgent_review INTEGER DEFAULT 0,
            department TEXT,
            additional_departments TEXT DEFAULT '[]',
            sentiment TEXT,
            sentiment_confidence REAL,
            summary TEXT,
            entities_json TEXT,
            status TEXT NOT NULL DEFAULT 'Pending',
            created_at TEXT NOT NULL
        )
    """)

    complaint_columns = [
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(complaints)"
        ).fetchall()
    ]

    if "status" not in complaint_columns:

        connection.execute("""
            ALTER TABLE complaints
            ADD COLUMN status TEXT NOT NULL DEFAULT 'Pending'
        """)

    if "additional_departments" not in complaint_columns:

        connection.execute("""
            ALTER TABLE complaints
            ADD COLUMN additional_departments TEXT DEFAULT '[]'
        """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS officers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS upload_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            uploaded_by INTEGER,
            total_pages INTEGER DEFAULT 0,
            candidate_count INTEGER DEFAULT 0,
            extraction_method TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (uploaded_by) REFERENCES officers(id)
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS complaint_candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id INTEGER NOT NULL,
            candidate_number INTEGER NOT NULL,
            page_number TEXT,
            detection_method TEXT,
            confidence TEXT,
            original_text TEXT NOT NULL,
            complaint_text TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Awaiting Review',
            reviewed_by INTEGER,
            reviewed_at TEXT,
            complaint_id INTEGER,
            error_message TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (batch_id) REFERENCES upload_batches(id),
            FOREIGN KEY (reviewed_by) REFERENCES officers(id),
            FOREIGN KEY (complaint_id) REFERENCES complaints(id),
            UNIQUE(batch_id, candidate_number)
        )
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_candidates_batch
        ON complaint_candidates(batch_id)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_candidates_status
        ON complaint_candidates(status)
    """)

    connection.commit()
    connection.close()

    print("SQLite database initialized successfully!")


# --------------------------------------------------
# OFFICER ACCOUNT CHECK
# --------------------------------------------------

def officer_accounts_exist():

    connection = get_database_connection()

    row = connection.execute("""
        SELECT COUNT(*) AS total
        FROM officers
    """).fetchone()

    connection.close()

    return row["total"] > 0


# --------------------------------------------------
# OFFICER REGISTRATION VALIDATION
# --------------------------------------------------

def validate_officer_registration(
    username,
    password,
    confirm_password
):

    if len(username) < 3:
        return "Username must contain at least 3 characters."

    if len(username) > 50:
        return "Username cannot exceed 50 characters."

    # Supports normal usernames and email addresses.
    # Examples:
    # naveen123
    # naveen_123
    # naveen.123
    # naveen123@gmail.com

    username_pattern = (
        r"[A-Za-z0-9_.-]+"
        r"(?:@[A-Za-z0-9.-]+\.[A-Za-z]{2,})?"
    )

    if not re.fullmatch(username_pattern, username):
        return (
            "Enter a valid username or email address. "
            "Usernames can contain letters, numbers, "
            "dots, hyphens and underscores."
        )

    if len(password) < 8:
        return "Password must have at least 8 characters."

    if password != confirm_password:
        return "Passwords do not match."

    return None


# --------------------------------------------------
# CREATE OFFICER ACCOUNT
# --------------------------------------------------

def create_officer_account(username, password):

    connection = get_database_connection()

    try:

        connection.execute("""
            INSERT INTO officers (
                username,
                password_hash,
                created_at
            )
            VALUES (?, ?, ?)
        """, (
            username,
            generate_password_hash(password),
            datetime.now().isoformat(timespec="seconds")
        ))

        connection.commit()

        return True, None

    except sqlite3.IntegrityError:

        connection.rollback()

        return (
            False,
            "This username already exists. Please choose another username."
        )

    except Exception:

        connection.rollback()

        app.logger.exception(
            "Officer account creation failed."
        )

        return (
            False,
            "Unable to create the officer account. Please try again."
        )

    finally:

        connection.close()


# --------------------------------------------------
# LOGIN REQUIRED DECORATOR
# --------------------------------------------------

def login_required(function):

    @wraps(function)
    def decorated_function(*args, **kwargs):

        if "officer_id" not in session:

            if request.path.startswith("/api/"):

                return jsonify({
                    "error": "Please log in to access this resource."
                }), 401

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return decorated_function


# --------------------------------------------------
# LOGIN PAGE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    if "officer_id" in session:
        return redirect(url_for("post_login"))

    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():

    if "officer_id" in session:
        return redirect(url_for("post_login"))

    error = None

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        connection = get_database_connection()

        officer = connection.execute("""
            SELECT id, username, password_hash
            FROM officers
            WHERE username = ?
        """, (username,)).fetchone()

        connection.close()

        if officer and check_password_hash(
            officer["password_hash"],
            password
        ):

            session.clear()
            session.permanent = True

            session["officer_id"] = officer["id"]
            session["officer_username"] = officer["username"]

            return redirect(url_for("post_login"))

        error = "Invalid username or password."

    return render_template(
        "login.html",
        page_mode="login",
        error=error,
        success=None
    )


# --------------------------------------------------
# FIRST-TIME ACCOUNT SETUP
# --------------------------------------------------

@app.route("/setup", methods=["GET", "POST"])
def setup():

    if officer_accounts_exist():
        return redirect(url_for("login"))

    return redirect(url_for("register_officer"))


# --------------------------------------------------
# REGISTER NEW OFFICER
# Uses the same login.html template
# --------------------------------------------------

@app.route("/register-officer", methods=["GET", "POST"])
def register_officer():

    error = None
    success = None

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        error = validate_officer_registration(
            username,
            password,
            confirm_password
        )

        if not error:

            created, registration_error = create_officer_account(
                username,
                password
            )

            if created:

                flash(
                    f"Officer account '{username}' registered successfully. "
                    "Please log in.",
                    "success"
                )

                session.clear()

                return redirect(url_for("login"))

            error = registration_error

    return render_template(
        "login.html",
        page_mode="register",
        error=error,
        success=success
    )


# --------------------------------------------------
# POST-LOGIN CHOICE PAGE
# --------------------------------------------------

@app.route("/post-login", methods=["GET"])
@login_required
def post_login():

    return render_template(
        "post_login.html",
        officer_username=session.get("officer_username")
    )


# --------------------------------------------------
# OFFICER LOGOUT
# --------------------------------------------------

@app.route("/logout", methods=["GET"])
@login_required
def logout():

    session.clear()

    return redirect(url_for("login"))


# --------------------------------------------------
# UTILITY FUNCTION
# --------------------------------------------------

def make_json_safe(value):

    return json.loads(
        json.dumps(value, default=str)
    )


# --------------------------------------------------
# DUPLICATE COMPLAINT CHECK
# --------------------------------------------------

def find_existing_duplicates(complaint_text):

    connection = get_database_connection()

    rows = connection.execute("""
        SELECT id, complaint_text
        FROM complaints
        ORDER BY id DESC
        LIMIT 200
    """).fetchall()

    connection.close()

    if not rows:
        return []

    complaints = [complaint_text]
    complaint_ids = ["NEW"]

    for row in rows:

        complaints.append(row["complaint_text"])
        complaint_ids.append(str(row["id"]))

    pairs = detect_duplicate_complaints(
        complaints=complaints,
        complaint_ids=complaint_ids,
        threshold=0.70
    )

    return [
        pair for pair in pairs
        if pair["complaint_id_1"] == "NEW"
        or pair["complaint_id_2"] == "NEW"
    ]


# --------------------------------------------------
# SECURITY CATEGORY DETECTION
# --------------------------------------------------

def contains_security_indicators(complaint_text):

    text = complaint_text.lower()

    security_patterns = [

        r"\bbeing threatened\b",
        r"\bthreatened by\b",
        r"\bthreatening passengers\b",
        r"\bthreatening a passenger\b",
        r"\bthreatening another passenger\b",
        r"\bthreatened to attack\b",
        r"\bafraid for (?:their|his|her) safety\b",

        r"\brequests? (?:railway )?police assistance\b",
        r"\basks? for (?:railway )?police assistance\b",
        r"\bneeds? (?:railway )?police assistance\b",

        r"\bphysical assault\b",
        r"\bpassenger attacked\b",
        r"\bpassenger was attacked\b",
        r"\bviolent attack\b",
        r"\battacked by\b",
        r"\bassaulted\b",

        r"\bstabbed\b",
        r"\bstabbing\b",
        r"\bstab wound\b",
        r"\bknife attack\b",
        r"\battacked with a knife\b",
        r"\battacked with a blade\b",

        r"\brobbery\b",
        r"\bmolestation\b",
        r"\bsexual harassment\b",

        r"\barmed person\b",
        r"\bweapon threat\b",
        r"\bcarrying a knife\b",
        r"\bcarrying a blade\b",
        r"\bwaving a knife\b",
        r"\bwaving a blade\b",
        r"\bbrandishing (?:a )?(?:knife|blade|gun|weapon)\b",

        r"\bpassenger safety is at risk\b",
        r"\bthreat to passenger safety\b",
        r"\bthreat to passengers\b"
    ]

    negation_patterns = [
        r"\bno\b",
        r"\bnot\b",
        r"\bnever\b",
        r"\bwithout\b",
        r"\bfalse alarm\b",
        r"\bruled out\b"
    ]

    for pattern in security_patterns:

        match = re.search(pattern, text)

        if not match:
            continue

        preceding_text = text[:match.start()]

        clauses = re.split(
            r"[.!?;\n]+",
            preceding_text
        )

        preceding_clause = (
            clauses[-1] if clauses else ""
        )

        preceding_words = preceding_clause.split()[-6:]

        preceding_context = " ".join(
            preceding_words
        )

        is_negated = any(
            re.search(
                negation_pattern + r"(?:\s+\w+){0,4}\s*$",
                preceding_context
            )
            for negation_pattern in negation_patterns
        )

        if is_negated:
            continue

        return True

    return False


# --------------------------------------------------
# NORMALIZE DEPARTMENT RECOMMENDATION
# --------------------------------------------------

def normalize_department_result(department_result):

    if not isinstance(department_result, dict):

        return {
            "recommended_department": str(department_result),
            "additional_departments": [],
            "reason": ""
        }

    primary = (
        department_result.get("recommended_department")
        or department_result.get("department")
        or "General Administration"
    )

    additional = department_result.get(
        "additional_departments",
        []
    )

    if not isinstance(additional, list):
        additional = []

    additional = list(dict.fromkeys(
        str(item).strip()
        for item in additional
        if str(item).strip()
        and str(item).strip() != str(primary).strip()
    ))

    normalized = dict(department_result)

    normalized["recommended_department"] = primary
    normalized["additional_departments"] = additional

    return normalized


# --------------------------------------------------
# COMPLAINT ANALYSIS
# --------------------------------------------------

def analyze_railway_complaint(complaint_text):

    category = category_model.predict(
        [complaint_text]
    )[0]

    if contains_security_indicators(complaint_text):
        category = "Security Issue"

    priority_result = predict_priority(
        complaint_text
    )

    department_result = recommend_department(
        category,
        complaint_text
    )

    department_result = normalize_department_result(
        department_result
    )

    sentiment_result = analyze_sentiment(
        complaint_text
    )

    entity_result = extract_entities(
        complaint_text
    )

    summary_result = summarize_complaint(
        complaint_text
    )

    duplicate_result = find_existing_duplicates(
        complaint_text
    )

    result = {
        "complaint_text": complaint_text,
        "category": category,
        "priority": priority_result,
        "department": department_result,
        "sentiment": sentiment_result,
        "entities": entity_result,
        "summary": summary_result,
        "potential_duplicates": duplicate_result
    }

    return make_json_safe(result)


# --------------------------------------------------
# SAVE ANALYZED COMPLAINT TO DATABASE
# --------------------------------------------------

def save_complaint(result):

    priority = result["priority"]

    department = normalize_department_result(
        result["department"]
    )

    sentiment = result["sentiment"]

    sentiment_label = (
        sentiment.get("final_sentiment")
        or sentiment.get("sentiment")
        or sentiment.get("label")
        or "Unknown"
    )

    confidence = sentiment.get("confidence")

    additional_departments = department.get(
        "additional_departments",
        []
    )

    connection = get_database_connection()

    try:

        cursor = connection.execute("""
            INSERT INTO complaints (
                complaint_text,
                category,
                predicted_priority,
                final_priority,
                is_emergency,
                needs_urgent_review,
                department,
                additional_departments,
                sentiment,
                sentiment_confidence,
                summary,
                entities_json,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result["complaint_text"],
            result["category"],
            priority.get("predicted_priority"),
            priority.get("final_priority"),
            int(priority.get("is_emergency", False)),
            int(priority.get("needs_urgent_review", False)),
            department.get("recommended_department"),
            json.dumps(
                additional_departments,
                ensure_ascii=False
            ),
            sentiment_label,
            confidence,
            result["summary"],
            json.dumps(
                result["entities"],
                ensure_ascii=False
            ),
            "Pending",
            datetime.now().isoformat(timespec="seconds")
        ))

        complaint_id = cursor.lastrowid

        connection.commit()

        return complaint_id

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# --------------------------------------------------
# NORMALIZE SEGMENTATION RESULTS
# --------------------------------------------------

def prepare_complaint_candidates(segmentation_result):

    candidates = []

    raw_candidates = segmentation_result.get(
        "complaints", []
    )

    for index, candidate in enumerate(
        raw_candidates,
        start=1
    ):

        if not isinstance(candidate, dict):
            continue

        candidate_text = (
            candidate.get("text")
            or candidate.get("complaint_text")
            or ""
        )

        if not candidate_text.strip():
            continue

        candidates.append({
            "number": index,
            "page": candidate.get(
                "page_number",
                candidate.get("page", "Unknown")
            ),
            "method": candidate.get(
                "method",
                "Unknown"
            ),
            "confidence": candidate.get(
                "confidence",
                "Unknown"
            ),
            "review_required": candidate.get(
                "review_required",
                True
            ),
            "text": candidate_text.strip()
        })

    return candidates


# --------------------------------------------------
# SAVE PDF BATCH AND DETECTED CANDIDATES
# --------------------------------------------------

def save_upload_batch(
    filename,
    total_pages,
    extraction_method,
    candidates
):

    connection = get_database_connection()

    try:

        cursor = connection.execute("""
            INSERT INTO upload_batches (
                filename,
                uploaded_by,
                total_pages,
                candidate_count,
                extraction_method,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            filename,
            session.get("officer_id"),
            total_pages,
            len(candidates),
            extraction_method,
            datetime.now().isoformat(timespec="seconds")
        ))

        batch_id = cursor.lastrowid

        for candidate in candidates:

            connection.execute("""
                INSERT INTO complaint_candidates (
                    batch_id,
                    candidate_number,
                    page_number,
                    detection_method,
                    confidence,
                    original_text,
                    complaint_text,
                    status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                batch_id,
                candidate["number"],
                str(candidate["page"]),
                candidate["method"],
                str(candidate["confidence"]),
                candidate["text"],
                candidate["text"],
                "Awaiting Review",
                datetime.now().isoformat(timespec="seconds")
            ))

        connection.commit()

        return batch_id

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# --------------------------------------------------
# GET CANDIDATES FOR A BATCH
# --------------------------------------------------

def get_batch_candidates(batch_id):

    connection = get_database_connection()

    rows = connection.execute("""
        SELECT *
        FROM complaint_candidates
        WHERE batch_id = ?
        ORDER BY candidate_number
    """, (batch_id,)).fetchall()

    connection.close()

    return [dict(row) for row in rows]


# --------------------------------------------------
# OFFICER DASHBOARD
# --------------------------------------------------

@app.route("/dashboard", methods=["GET"])
@login_required
def dashboard():

    return render_template("dashboard.html")


# --------------------------------------------------
# COMPLAINT ANALYSIS PAGE
# --------------------------------------------------

@app.route("/analyze", methods=["GET"])
@login_required
def analyze_page():

    return render_template("analyze_complaint.html")


# --------------------------------------------------
# COMPLAINT MANAGEMENT PAGE
# --------------------------------------------------

@app.route("/complaints", methods=["GET"])
@login_required
def complaint_list_page():

    return render_template("complaint_list.html")


# --------------------------------------------------
# PDF COMPLAINT UPLOAD PAGE
# --------------------------------------------------

@app.route(
    "/upload-complaint",
    methods=["GET", "POST"]
)
@login_required
def upload_complaint_page():

    if request.method == "GET":

        return render_template(
            "analyze_complaint.html"
        )

    uploaded_file = request.files.get("pdf_file")

    if uploaded_file is None or uploaded_file.filename == "":

        return render_template(
            "analyze_complaint.html",
            error="Please select a PDF file."
        )

    filename = uploaded_file.filename

    if not filename.lower().endswith(".pdf"):

        return render_template(
            "analyze_complaint.html",
            error="Invalid file type. Please upload a PDF file."
        )

    try:

        pdf_bytes = uploaded_file.read()

        if not pdf_bytes:

            return render_template(
                "analyze_complaint.html",
                error="The uploaded PDF file is empty."
            )

        if not pdf_bytes.startswith(b"%PDF-"):

            return render_template(
                "analyze_complaint.html",
                error="The uploaded file is not a valid PDF."
            )

        with pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as pdf_document:

            extracted_pages = []

            total_pages = len(pdf_document)

            ocr_pages = 0
            text_pages = 0

            for page_number, page in enumerate(
                pdf_document,
                start=1
            ):

                page_text = page.get_text("text").strip()

                if page_text:

                    text_pages += 1

                    extracted_pages.append(
                        f"--- Page {page_number} (Text Extraction) ---\n"
                        f"{page_text}"
                    )

                else:

                    try:

                        pixmap = page.get_pixmap(
                            matrix=pymupdf.Matrix(2, 2),
                            alpha=False
                        )

                        image_bytes = pixmap.tobytes("png")

                        image = Image.open(
                            BytesIO(image_bytes)
                        )

                        page_text = pytesseract.image_to_string(
                            image,
                            lang="eng"
                        ).strip()

                        if page_text:

                            ocr_pages += 1

                            extracted_pages.append(
                                f"--- Page {page_number} (OCR) ---\n"
                                f"{page_text}"
                            )

                        else:

                            extracted_pages.append(
                                f"--- Page {page_number} ---\n"
                                "[No readable text found on this page.]"
                            )

                    except pytesseract.TesseractNotFoundError:

                        raise RuntimeError(
                            "Tesseract OCR was not found. "
                            "Please check the Tesseract installation path."
                        )

                    except pytesseract.TesseractError as ocr_error:

                        app.logger.exception(
                            "Tesseract OCR failed on page %s.",
                            page_number
                        )

                        raise RuntimeError(
                            "OCR could not process page "
                            f"{page_number}: {ocr_error}"
                        )

            extracted_text = "\n\n".join(
                extracted_pages
            )

        if text_pages + ocr_pages == 0:

            return render_template(
                "analyze_complaint.html",
                error=(
                    "No readable text was found in this PDF. "
                    "Please upload a clearer document."
                )
            )

        if ocr_pages > 0 and text_pages > 0:
            extraction_method = "Text Extraction and OCR"

        elif ocr_pages > 0:
            extraction_method = "OCR"

        else:
            extraction_method = "Text Extraction"

        segmentation_error = None
        complaint_candidates = []
        candidate_count = 0

        try:

            segmentation_result = segment_complaints(
                extracted_text
            )

            complaint_candidates = prepare_complaint_candidates(
                segmentation_result
            )

            candidate_count = len(
                complaint_candidates
            )

        except Exception:

            app.logger.exception(
                "Complaint segmentation failed."
            )

            segmentation_error = (
                "Text extraction succeeded, but complaint "
                "segmentation could not be completed. "
                "Please review the extracted text."
            )

        batch_id = save_upload_batch(
            filename,
            total_pages,
            extraction_method,
            complaint_candidates
        )

        stored_candidates = get_batch_candidates(
            batch_id
        )

        success_message = (
            "PDF uploaded and text extracted successfully. "
            f"Extraction method: {extraction_method}. "
            "Detected candidates are awaiting officer review."
        )

        return render_template(
            "analyze_complaint.html",
            success=success_message,
            extracted_text=extracted_text,
            total_pages=total_pages,
            uploaded_filename=filename,
            extraction_method=extraction_method,
            ocr_pages=ocr_pages,
            text_pages=text_pages,
            complaint_candidates=stored_candidates,
            candidate_count=candidate_count,
            segmentation_error=segmentation_error,
            batch_id=batch_id
        )

    except RuntimeError as error:

        app.logger.error(
            "PDF OCR processing error: %s",
            error
        )

        return render_template(
            "analyze_complaint.html",
            error=str(error)
        )

    except Exception:

        app.logger.exception(
            "PDF upload or text extraction failed."
        )

        return render_template(
            "analyze_complaint.html",
            error=(
                "Unable to read this PDF. "
                "Please check that the document is valid and try again."
            )
        )


# --------------------------------------------------
# REVIEW AND APPROVE / REJECT CANDIDATE
# --------------------------------------------------

@app.route(
    "/candidate/<int:candidate_id>/review",
    methods=["POST"]
)
@login_required
def review_candidate(candidate_id):

    action = request.form.get(
        "action", ""
    ).strip().lower()

    edited_text = request.form.get(
        "complaint_text", ""
    ).strip()

    if action not in ["approve", "reject"]:

        flash("Invalid review action.", "error")

        return redirect(
            request.referrer or url_for("upload_complaint_page")
        )

    if action == "approve" and not edited_text:

        flash(
            "Complaint text cannot be empty.",
            "error"
        )

        return redirect(
            request.referrer or url_for("upload_complaint_page")
        )

    connection = get_database_connection()

    candidate = connection.execute("""
        SELECT *
        FROM complaint_candidates
        WHERE id = ?
    """, (candidate_id,)).fetchone()

    if candidate is None:

        connection.close()

        flash("Complaint candidate not found.", "error")

        return redirect(url_for("upload_complaint_page"))

    if candidate["status"] != "Awaiting Review":

        connection.close()

        flash(
            "This candidate has already been reviewed or is being processed.",
            "error"
        )

        return redirect(
            url_for(
                "view_upload_batch",
                batch_id=candidate["batch_id"]
            )
        )

    batch_id = candidate["batch_id"]

    if action == "reject":

        connection.execute("""
            UPDATE complaint_candidates
            SET
                complaint_text = ?,
                status = 'Rejected',
                reviewed_by = ?,
                reviewed_at = ?,
                error_message = NULL
            WHERE id = ?
              AND status = 'Awaiting Review'
        """, (
            edited_text or candidate["complaint_text"],
            session["officer_id"],
            datetime.now().isoformat(timespec="seconds"),
            candidate_id
        ))

        connection.commit()
        connection.close()

        flash(
            "Complaint candidate rejected and retained for audit.",
            "success"
        )

        return redirect(
            url_for(
                "view_upload_batch",
                batch_id=batch_id
            )
        )

    cursor = connection.execute("""
        UPDATE complaint_candidates
        SET
            complaint_text = ?,
            status = 'Processing',
            reviewed_by = ?,
            reviewed_at = ?,
            error_message = NULL
        WHERE id = ?
          AND status = 'Awaiting Review'
    """, (
        edited_text,
        session["officer_id"],
        datetime.now().isoformat(timespec="seconds"),
        candidate_id
    ))

    connection.commit()
    connection.close()

    if cursor.rowcount != 1:

        flash(
            "This candidate is already being reviewed.",
            "error"
        )

        return redirect(
            url_for(
                "view_upload_batch",
                batch_id=batch_id
            )
        )

    try:

        result = analyze_railway_complaint(
            edited_text
        )

        complaint_id = save_complaint(result)

        connection = get_database_connection()

        connection.execute("""
            UPDATE complaint_candidates
            SET
                status = 'Approved',
                complaint_id = ?,
                error_message = NULL
            WHERE id = ?
              AND status = 'Processing'
        """, (
            complaint_id,
            candidate_id
        ))

        connection.commit()
        connection.close()

        flash(
            f"Candidate approved, analyzed and saved as complaint #{complaint_id}.",
            "success"
        )

    except Exception as error:

        app.logger.exception(
            "Approved candidate analysis failed."
        )

        connection = get_database_connection()

        connection.execute("""
            UPDATE complaint_candidates
            SET
                status = 'Awaiting Review',
                error_message = ?
            WHERE id = ?
              AND status = 'Processing'
        """, (
            str(error)[:1000],
            candidate_id
        ))

        connection.commit()
        connection.close()

        flash(
            "AI analysis failed. The candidate has been returned "
            "to Awaiting Review. Please try again.",
            "error"
        )

    return redirect(
        url_for(
            "view_upload_batch",
            batch_id=batch_id
        )
    )


# --------------------------------------------------
# VIEW AN UPLOADED PDF BATCH
# --------------------------------------------------

@app.route(
    "/upload-batch/<int:batch_id>",
    methods=["GET"]
)
@login_required
def view_upload_batch(batch_id):

    connection = get_database_connection()

    batch = connection.execute("""
        SELECT *
        FROM upload_batches
        WHERE id = ?
    """, (batch_id,)).fetchone()

    connection.close()

    if batch is None:
        return "Upload batch not found.", 404

    candidates = get_batch_candidates(batch_id)

    counts = {
        "Awaiting Review": 0,
        "Processing": 0,
        "Approved": 0,
        "Rejected": 0
    }

    for candidate in candidates:

        status = candidate["status"]

        if status in counts:
            counts[status] += 1

    return render_template(
        "analyze_complaint.html",
        batch=dict(batch),
        complaint_candidates=candidates,
        candidate_count=len(candidates),
        review_counts=counts,
        review_only=True
    )


# --------------------------------------------------
# INDIVIDUAL COMPLAINT DETAILS PAGE
# --------------------------------------------------

@app.route(
    "/complaint/<int:complaint_id>",
    methods=["GET"]
)
@login_required
def complaint_details_page(complaint_id):

    connection = get_database_connection()

    row = connection.execute("""
        SELECT *
        FROM complaints
        WHERE id = ?
    """, (complaint_id,)).fetchone()

    connection.close()

    if row is None:
        return "Complaint not found.", 404

    complaint = dict(row)

    try:

        complaint["entities"] = json.loads(
            complaint.pop("entities_json") or "{}"
        )

    except (TypeError, json.JSONDecodeError):

        complaint["entities"] = {}

    try:

        complaint["additional_departments"] = json.loads(
            complaint.get("additional_departments") or "[]"
        )

    except (TypeError, json.JSONDecodeError):

        complaint["additional_departments"] = []

    complaint["is_emergency"] = bool(
        complaint.get("is_emergency")
    )

    complaint["needs_urgent_review"] = bool(
        complaint.get("needs_urgent_review")
    )

    return render_template(
        "complaint_details.html",
        complaint=complaint
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "healthy",
        "category_model": config.CATEGORY_MODEL_PATH.exists(),
        "priority_model": config.PRIORITY_MODEL_PATH.exists(),
        "database": config.DATABASE_PATH.exists()
    })


# --------------------------------------------------
# ANALYZE COMPLAINT API
# --------------------------------------------------

@app.route("/api/analyze", methods=["POST"])
@login_required
def analyze_complaint():

    data = request.get_json(silent=True)

    if not data:

        return jsonify({
            "error": "Please provide complaint data in JSON format."
        }), 400

    complaint_text = data.get(
        "complaint_text", ""
    )

    if (
        not isinstance(complaint_text, str)
        or not complaint_text.strip()
    ):

        return jsonify({
            "error": "Complaint text cannot be empty."
        }), 400

    complaint_text = complaint_text.strip()

    try:

        result = analyze_railway_complaint(
            complaint_text
        )

        complaint_id = save_complaint(result)

        return jsonify({
            "message": "Complaint analyzed and saved successfully.",
            "complaint_id": complaint_id,
            "result": result
        }), 200

    except Exception as error:

        app.logger.exception(
            "Complaint analysis failed."
        )

        return jsonify({
            "error": "Complaint analysis failed.",
            "details": str(error)
        }), 500


# --------------------------------------------------
# VIEW SAVED COMPLAINTS API
# --------------------------------------------------

@app.route("/api/complaints", methods=["GET"])
@login_required
def get_complaints():

    connection = get_database_connection()

    rows = connection.execute("""
        SELECT *
        FROM complaints
        ORDER BY
            CASE final_priority
                WHEN 'Critical' THEN 1
                WHEN 'High' THEN 2
                WHEN 'Medium' THEN 3
                WHEN 'Low' THEN 4
                ELSE 5
            END,
            id DESC
    """).fetchall()

    connection.close()

    complaints = []

    for row in rows:

        item = dict(row)

        try:

            item["entities"] = json.loads(
                item.pop("entities_json") or "{}"
            )

        except (TypeError, json.JSONDecodeError):

            item["entities"] = {}

        try:

            item["additional_departments"] = json.loads(
                item.get("additional_departments") or "[]"
            )

        except (TypeError, json.JSONDecodeError):

            item["additional_departments"] = []

        item["is_emergency"] = bool(
            item.get("is_emergency")
        )

        item["needs_urgent_review"] = bool(
            item.get("needs_urgent_review")
        )

        complaints.append(item)

    return jsonify({
        "total_complaints": len(complaints),
        "complaints": complaints
    })



# --------------------------------------------------
# UPDATE COMPLAINT STATUS API
# --------------------------------------------------

@app.route(
    "/api/complaints/<int:complaint_id>/status",
    methods=["POST"]
)
@login_required
def update_complaint_status(complaint_id):

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please provide status in JSON format."
        }), 400

    new_status = data.get("status")

    allowed_statuses = [
        "Pending",
        "Under Review",
        "Resolved",
        "Rejected"
    ]

    if new_status not in allowed_statuses:
        return jsonify({
            "error": (
                "Invalid status. Choose Pending, "
                "Under Review, Resolved, or Rejected."
            )
        }), 400

    connection = get_database_connection()

    existing = connection.execute("""
        SELECT id
        FROM complaints
        WHERE id = ?
    """, (complaint_id,)).fetchone()

    if existing is None:
        connection.close()
        return jsonify({
            "error": "Complaint not found."
        }), 404

    connection.execute("""
        UPDATE complaints
        SET status = ?
        WHERE id = ?
    """, (new_status, complaint_id))

    connection.commit()
    connection.close()

    return jsonify({
        "message": "Complaint status updated successfully.",
        "complaint_id": complaint_id,
        "status": new_status
    }), 200

# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    initialize_database()

    print("\n" + "=" * 60)
    print(
        "AI-BASED RAILWAY COMPLAINT CLASSIFICATION, "
        "PRIORITIZATION AND ROUTING SYSTEM"
    )
    print("=" * 60)

    print("Login:                  http://127.0.0.1:5000/login")
    print("First-time Setup:       http://127.0.0.1:5000/setup")
    print("Officer Registration:   http://127.0.0.1:5000/register-officer")
    print("Post-login Choices:     http://127.0.0.1:5000/post-login")
    print("Dashboard:              http://127.0.0.1:5000/dashboard")
    print("Analysis:                http://127.0.0.1:5000/analyze")
    print("Complaints:              http://127.0.0.1:5000/complaints")
    print("PDF Upload:              http://127.0.0.1:5000/upload-complaint")

    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
