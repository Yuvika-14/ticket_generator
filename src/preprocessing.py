"""
Text Preprocessing Module for Support Ticket Classifier.

This module provides reusable functions to clean and normalize text inputs
before feature extraction (TF-IDF vectorization).
"""

import re
import pandas as pd


def preprocess_text(text: str) -> str:
    """
    Clean and normalize raw input text for natural language processing.
    
    Steps performed:
    1. Lowercasing: Ensures consistency (e.g. 'Billing' and 'billing' are treated identically).
    2. URL Removal: Strips web links (http, https, www) which carry high variance and noise.
    3. Email Removal: Strips email addresses so specific personal emails do not become features.
    4. Punctuation & Noise Removal: Keeps alphanumeric characters and spaces while removing special
       symbols, preserving domain words (e.g. '500', 'v2', '401k', 'w-2' -> 'w2').
    5. Whitespace Normalization: Collapses multiple spaces/newlines into a single clean space.
    """
    if not isinstance(text, str):
        return ""

    # Step 1: Convert text to lowercase for uniformity
    cleaned = text.lower()

    # Step 2: Remove URLs (http://, https://, www.example.com)
    cleaned = re.sub(r'https?://\S+|www\.\S+', ' ', cleaned)

    # Step 3: Remove email addresses (e.g. user@domain.com)
    cleaned = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', ' ', cleaned)

    # Step 4: Remove punctuation and noise while retaining alphanumeric characters and spaces.
    # We replace punctuation with spaces to avoid accidental word concatenation (e.g. "error.Please" -> "error Please").
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', cleaned)

    # Step 5: Normalize multiple whitespaces into a single space
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    return cleaned


def combine_and_preprocess(subject: str | float | None, body: str | float | None) -> str:
    """
    Safely combine subject and body strings and run full preprocessing pipeline.
    
    Handles missing/None/NaN values gracefully so that tickets missing either
    the subject or the body can still be classified reliably.
    """
    # Safely convert inputs to string, converting NaN/None to empty string
    subj_str = "" if (subject is None or pd.isna(subject)) else str(subject)
    body_str = "" if (body is None or pd.isna(body)) else str(body)

    # Combine subject and body with a space separator
    combined_raw = f"{subj_str} {body_str}".strip()

    # Apply text preprocessing
    return preprocess_text(combined_raw)
