"""
Unit Test Suite for Support Ticket Classification System.

Tests cover:
1. Text preprocessing
2. Successful classification
3. Missing subject handling
4. Missing body handling
5. Empty ticket error handling
6. Confidence threshold routing logic
7. Priority detection logic
"""

import os
import pytest
from src.preprocessing import preprocess_text, combine_and_preprocess
from src.model import build_pipeline, train_and_evaluate
from src.classifier import TicketClassifier, detect_priority, CONFIDENCE_THRESHOLD

DATA_PATH = os.path.join("data", "support_tickets.csv")


def test_preprocessing():
    """Test text lowercasing, url/email removal, punctuation handling, and null safety."""
    raw = "Hello! Check https://example.com and contact admin@test.com for Invoice #102."
    cleaned = preprocess_text(raw)

    assert "https" not in cleaned
    assert "admin@test.com" not in cleaned
    assert cleaned.islower()
    assert "invoice" in cleaned
    assert "102" in cleaned

    # Test combine_and_preprocess with missing values
    combined = combine_and_preprocess(None, "Database is down!")
    assert "database" in combined
    assert "down" in combined

    combined_subj_only = combine_and_preprocess("Refund needed", None)
    assert "refund" in combined_subj_only


def test_priority_detection():
    """Test rule-based priority tagging for urgent vs normal tickets."""
    urgent_ticket = ("Critical server outage", "Our app is completely down in production!")
    assert detect_priority(urgent_ticket[0], urgent_ticket[1]) == "Urgent"

    asap_ticket = ("Need invoice", "Please send this asap")
    assert detect_priority(asap_ticket[0], asap_ticket[1]) == "Urgent"

    normal_ticket = ("Office hours", "What time does the office open?")
    assert detect_priority(normal_ticket[0], normal_ticket[1]) == "Normal"


def test_empty_ticket_handling():
    """Test that empty subject and body return an error dict safely without crashing."""
    pipeline = build_pipeline()

    classifier = TicketClassifier(pipeline)
    res = classifier.classify_ticket("", "   ")

    assert "error" in res
    assert res["category"] is None
    assert res["routing"] == "Invalid Ticket"


@pytest.fixture
def trained_classifier():
    """Fixture returning a classifier trained on the support_tickets.csv dataset."""
    assert os.path.exists(DATA_PATH), f"Dataset missing at {DATA_PATH}"
    metrics = train_and_evaluate(DATA_PATH)
    return TicketClassifier(metrics["pipeline"], threshold=CONFIDENCE_THRESHOLD)


def test_successful_classification(trained_classifier):
    """Test classification of a valid billing ticket."""
    result = trained_classifier.classify_ticket(
        "Duplicate payment deduction",
        "I was charged twice on my credit card for invoice #48291. Please refund."
    )

    assert result["category"] == "Billing"
    assert result["confidence"] > 0.0
    assert "Auto-route to Billing" in result["routing"]
    assert result["priority"] == "Normal"


def test_missing_subject_classification(trained_classifier):
    """Test classification when subject is missing/None."""
    result = trained_classifier.classify_ticket(
        None,
        "Our production database connection is timing out with HTTP 500 error."
    )

    assert result["category"] in ["Technical", "Billing", "HR", "General"]
    assert result["confidence"] > 0.0


def test_missing_body_classification(trained_classifier):
    """Test classification when body is missing/None."""
    result = trained_classifier.classify_ticket(
        "W-2 tax form download request for payroll",
        None
    )

    assert result["category"] == "HR"
    assert result["confidence"] > 0.0


def test_confidence_threshold_routing():
    """Test that setting a high threshold routes uncertain tickets to 'Needs Human Review'."""
    pipeline = build_pipeline()
    # Dummy mock fit or trained classifier with high threshold
    metrics = train_and_evaluate(DATA_PATH)
    high_threshold_classifier = TicketClassifier(metrics["pipeline"], threshold=0.999)

    result = high_threshold_classifier.classify_ticket(
        "Short vague question",
        "Something happened yesterday."
    )

    # Predicted category should still be returned, but routing should be Needs Human Review
    assert result["category"] is not None
    assert result["routing"] == "Needs Human Review"
