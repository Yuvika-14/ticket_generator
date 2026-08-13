"""
Main Entry Point for Support Ticket Classification Tool.

Executes model training, evaluation metrics display, 5 unseen sample ticket inference,
and interactive CLI mode.
"""

import os
import sys
import argparse
import pandas as pd

# Add root directory to path for clean imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import train_and_evaluate, save_model, load_saved_model
from src.classifier import TicketClassifier, CONFIDENCE_THRESHOLD

DATA_PATH = os.path.join("data", "support_tickets.csv")
MODEL_PATH = "model.joblib"

# 5 Unseen Sample Tickets (Not in training dataset)
UNSEEN_TICKETS = [
    {
        "name": "1. Billing (Duplicate Charge)",
        "subject": "Double payment deduction on invoice #9012",
        "body": "I checked my bank statement today and saw two charges of $99 for the same monthly invoice. Please issue a refund for the extra deduction asap."
    },
    {
        "name": "2. Technical (Server Error)",
        "subject": "Production API throwing 502 Bad Gateway",
        "body": "Our application servers are unable to reach the API endpoint. Getting HTTP 502 connection timeout error. Critical outage for production users!"
    },
    {
        "name": "3. HR (Leave Policy Inquiry)",
        "subject": "Parental leave policy and paid time off balance",
        "body": "Hi HR team, could you please send me the latest document on parental leave policy? Also wanting to confirm how many PTO days carry over into next year."
    },
    {
        "name": "4. General (Company Information)",
        "subject": "Inquiry about annual tech summit and press kit",
        "body": "Hello, I am interested in attending your upcoming annual tech summit. Where can I find the event schedule and download the press media kit?"
    },
    {
        "name": "5. Ambiguous / Low-Confidence Ticket",
        "subject": "Quick question",
        "body": "Hey there, I need some help with my thing from last week. Can someone check it out?"
    }
]


def print_evaluation_summary(metrics: dict) -> None:
    """Print formatted evaluation metrics, explanations, and confusion matrix."""
    print("=" * 70)
    print("                MODEL EVALUATION RESULTS")
    print("=" * 70)
    print(f"Dataset Size: {metrics['train_size'] + metrics['test_size']} samples (Train: {metrics['train_size']}, Test: {metrics['test_size']})")
    print(f"Accuracy  : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision : {metrics['macro_precision'] * 100:.2f}% (Macro Avg)")
    print(f"Recall    : {metrics['macro_recall'] * 100:.2f}% (Macro Avg)")
    print(f"F1-Score  : {metrics['macro_f1'] * 100:.2f}% (Macro Avg)")
    print("-" * 70)
    print("\nMETRIC DEFINITIONS:")
    print("• Accuracy : Percentage of all tickets classified correctly across all categories.")
    print("• Precision: Among tickets predicted as a category, how many actually belonged to it.")
    print("• Recall   : Among tickets actually belonging to a category, how many the model identified.")
    print("• F1-score : Harmonic mean balancing precision and recall into a single score.")
    print("-" * 70)
    print("\nCLASSIFICATION REPORT:")
    print(metrics['classification_report_str'])
    print("-" * 70)
    print("\nCONFUSION MATRIX:")
    labels = metrics['labels']
    cm = metrics['confusion_matrix']
    header = f"{'Actual / Pred':<15}" + "".join([f"{lbl:>12}" for lbl in labels])
    print(header)
    for i, label in enumerate(labels):
        row = f"{label:<15}" + "".join([f"{cm[i][j]:>12}" for j in range(len(labels))])
        print(row)
    print("\nHOW TO INTERPRET THE CONFUSION MATRIX:")
    print("Rows represent the actual true category; columns represent model predictions.")
    print("Diagonal values show correct predictions. Off-diagonal values show misclassifications.")
    print("For example, if row 'Billing' has a value of 1 under column 'Technical', it means")
    print("1 actual Billing ticket was mistakenly predicted as Technical.\n")
    print("=" * 70)


def run_unseen_tickets(classifier: TicketClassifier) -> None:
    """Run the 5 unseen sample tickets through the trained classifier."""
    print("\n" + "=" * 70)
    print("          EVALUATING 5 UNSEEN SAMPLE TICKETS (INFERENCE DEMO)")
    print("=" * 70)

    for i, t in enumerate(UNSEEN_TICKETS, start=1):
        result = classifier.classify_ticket(t["subject"], t["body"])
        print(f"\n--- Ticket {i}: {t['name']} ---")
        print(f"Subject           : {t['subject']}")
        print(f"Body              : {t['body']}")
        print(f"Predicted Category: {result['category']}")
        print(f"Confidence        : {result['confidence_percentage']} ({result['confidence']:.4f})")
        print(f"Priority          : {result['priority']}")
        print(f"Routing Decision  : {result['routing']}")
    print("=" * 70 + "\n")


def run_cli_demo(classifier: TicketClassifier) -> None:
    """Interactive CLI loop for real-time ticket classification."""
    print("\n" + "=" * 70)
    print("             SUPPORT TICKET CLASSIFIER - LIVE DEMO CLI")
    print("=" * 70)
    print(f"Confidence Threshold set to {CONFIDENCE_THRESHOLD * 100:.0f}%.")
    print("Type 'exit' or 'quit' at any prompt to terminate.\n")

    while True:
        try:
            print("-" * 50)
            subject = input("Enter Subject : ").strip()
            if subject.lower() in ["exit", "quit"]:
                print("Exiting CLI demo. Goodbye!")
                break

            body = input("Enter Body    : ").strip()
            if body.lower() in ["exit", "quit"]:
                print("Exiting CLI demo. Goodbye!")
                break

            result = classifier.classify_ticket(subject, body)

            if "error" in result and result.get("category") is None:
                print(f"\n[ERROR] {result['error']}\n")
                continue

            print("\nResult:")
            print("-" * 35)
            print(f"Category  : {result['category']}")
            print(f"Confidence: {result['confidence_percentage']}")
            print(f"Priority  : {result['priority']}")
            print(f"Routing   : {result['routing']}")
            print("-" * 35 + "\n")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting CLI demo. Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description="Support Ticket Classifier CLI")
    parser.add_argument("--train-only", action="store_true", help="Train and evaluate model, then exit.")
    parser.add_argument("--unseen-only", action="store_true", help="Run 5 unseen sample tickets, then exit.")
    parser.add_argument("--cli-only", action="store_true", help="Run interactive CLI directly.")
    args = parser.parse_args()

    # 1. Train and evaluate model
    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}")
        sys.exit(1)

    print("Training model pipeline on support_tickets.csv...")
    metrics = train_and_evaluate(DATA_PATH, MODEL_PATH)
    pipeline = metrics["pipeline"]
    classifier = TicketClassifier(pipeline, threshold=CONFIDENCE_THRESHOLD)

    if args.train_only:
        print_evaluation_summary(metrics)
        return

    if args.unseen_only:
        run_unseen_tickets(classifier)
        return

    if args.cli_only:
        run_cli_demo(classifier)
        return

    # Default full pipeline run
    print_evaluation_summary(metrics)
    run_unseen_tickets(classifier)
    run_cli_demo(classifier)


if __name__ == "__main__":
    main()
