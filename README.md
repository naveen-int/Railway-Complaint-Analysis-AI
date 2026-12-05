# AI-Based-Railway-Complaint-Classification-Prioritization-and-Routing-System
An AI-based system using NLP to classify railway complaints, predict their priority, and assign them to the appropriate departments for faster resolution.

## Project Overview

Railway departments receive complaints related to train delays, cleanliness, food quality, security, maintenance, and other passenger issues. Analysing these complaints manually can be time-consuming.

This project aims to automate the complaint analysis process and help railway officers identify important issues, prioritize complaints, and make better decisions.

## Key Features

- **Individual Complaint Analysis:** Analyse complaints entered directly by railway officers.
- **Bulk Complaint Analysis:** Process multiple complaints through CSV and Excel uploads.
- **PDF Processing:** Extract complaint text from PDF documents.
- **Complaint Classification:** Identify the main issue using Machine Learning.
- **Priority Prediction:** Classify complaints into Critical, High, Medium, and Low.
- **Department Recommendation:** Suggest the appropriate railway department.
- **Sentiment Analysis:** Identify Positive, Negative, and Neutral sentiments.
- **Entity Extraction:** Extract train numbers, station names, coach numbers, and dates.
- **Duplicate Detection:** Identify similar or repeated complaints.
- **Analytics Dashboard:** Display complaint statistics and priority-based analysis.

## Machine Learning & NLP

| Component | Technique |
|---|---|
| Complaint Classification | SVM |
| Priority Prediction | Random Forest |
| Text Feature Extraction | TF-IDF |
| Sentiment Analysis | DistilBERT |
| Named Entity Recognition | spaCy |
| Duplicate Detection | Cosine Similarity |
| Department Recommendation | Rule-Based Mapping |

## Technology Stack

- **Programming Language:** Python
- **Frontend:** HTML, CSS, JavaScript
- **Backend:** Flask
- **Database:** SQLite
- **Machine Learning:** Scikit-learn
- **NLP:** NLTK, spaCy
- **Data Processing:** Pandas, NumPy
- **PDF Extraction:** PyMuPDF
- **OCR:** Tesseract
- **Visualization:** Matplotlib, Plotly

## System Workflow

1. Railway officer logs into the application.
2. Enters a complaint or uploads a PDF, CSV, or Excel file.
3. The system extracts and preprocesses complaint text.
4. ML models classify complaints and predict priority.
5. NLP techniques analyse sentiment and extract important information.
6. The system recommends the responsible department.
7. Results are displayed in the officer dashboard.
8. Bulk complaints are sorted according to priority.

## Expected Outcome

The system aims to:
- Reduce manual complaint analysis.
- Identify urgent railway complaints.
- Improve complaint classification and prioritization.
- Support appropriate department recommendations.
- Simplify bulk complaint analysis.

## Project Information

- **Project Type:** College Mini Project
- **Domain:** Artificial Intelligence & Machine Learning
- **Focus Areas:** Machine Learning, NLP, Text Classification
- **Project Status:** Under Development
