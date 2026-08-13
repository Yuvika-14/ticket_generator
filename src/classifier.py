"""
Ticket Classifier Inference and Routing Engine.

Handles single-ticket real-time inference, priority detection, confidence scoring,
and human-review fallback routing.
"""

import re
from typing import Any, Dict
from sklearn.pipeline import Pipeline
from src.preprocessing import combine_and_preprocess

# Default Configuration Constants
CONFIDENCE_THRESHOLD = 0.60

# Priority Keywords for independent rule-based priority tagging
PRIORITY_KEYWORDS = [
    "urgent",
    "asap",
    "critical",
    "down",
    "outage",
    "not working",
    "blocked",
    "production down"
]


def detect_priority(subject: str | None, body: str | None) -> str:
    """
    Independent rule-based priority classifier.
    
    Checks raw subject and body text for urgent operational keywords/phrases.
    Returns 'Urgent' if any high-priority keyword is present, otherwise 'Normal'.
    """
    combined_raw = f"{subject or ''} {body or ''}".lower()
    for keyword in PRIORITY_KEYWORDS:
        # Match keyword as word boundary or exact phrase
        if re.search(r'\b' + re.escape(keyword) + r'\b', combined_raw):
            return "Urgent"
    return "Normal"


class TicketClassifier:
    """
    Wrapper class for model inference and routing.
    Holds trained scikit-learn Pipeline in memory to avoid retraining per ticket.
    """

    def __init__(self, pipeline: Pipeline, threshold: float = CONFIDENCE_THRESHOLD):
        self.pipeline = pipeline
        self.threshold = threshold

    def classify_ticket(self, subject: str | None, body: str | None) -> Dict[str, Any]:
        """
        Classify a single incoming ticket using the pre-trained model.
        
        Returns structured dictionary containing:
        - category: Predicted category string
        - confidence: Class probability float (0.0 to 1.0)
        - confidence_percentage: Formatted percentage string (e.g. "94.2%")
        - priority: Rule-based priority ('Urgent' or 'Normal')
        - routing: Actionable routing decision ('Auto-route to <category>' or 'Needs Human Review')
        - error: Error message string if ticket is empty
        """
        # Edge case check: empty ticket
        subj_str = (subject or "").strip()
        body_str = (body or "").strip()
        if not subj_str and not body_str:
            return {
                "error": "Ticket must contain a subject or body.",
                "category": None,
                "confidence": 0.0,
                "confidence_percentage": "0.0%",
                "priority": "Normal",
                "routing": "Invalid Ticket"
            }

        # 1. Detect Priority independently via rule-based keyword matcher
        priority = detect_priority(subject, body)

        # 2. Preprocess text (combining subject + body safely)
        cleaned_text = combine_and_preprocess(subject, body)

        # 3. Model Prediction & Probability distribution
        probs = self.pipeline.predict_proba([cleaned_text])[0]
        classes = self.pipeline.classes_

        # Highest probability index
        max_idx = int(probs.argmax())
        predicted_category = str(classes[max_idx])
        confidence_score = float(probs[max_idx])
        confidence_pct = f"{confidence_score * 100:.1f}%"

        # 4. Confidence Thresholding & Routing Logic
        if confidence_score >= self.threshold:
            routing_decision = f"Auto-route to {predicted_category}"
        else:
            routing_decision = "Needs Human Review"

        return {
            "category": predicted_category,
            "confidence": round(confidence_score, 4),
            "confidence_percentage": confidence_pct,
            "priority": priority,
            "routing": routing_decision
        }


def classify_single_ticket(
    pipeline: Pipeline,
    subject: str | None,
    body: str | None,
    threshold: float = CONFIDENCE_THRESHOLD
) -> Dict[str, Any]:
    """
    Convenience standalone function for real-time ticket classification.
    """
    classifier = TicketClassifier(pipeline, threshold=threshold)
    return classifier.classify_ticket(subject, body)
