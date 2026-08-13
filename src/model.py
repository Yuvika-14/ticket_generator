"""
Model Training and Pipeline Management for Support Ticket Classifier.

Uses TF-IDF Vectorization with unigrams and bigrams combined with Logistic Regression
inside a scikit-learn Pipeline.
"""

import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import combine_and_preprocess

# Expected categories
VALID_CATEGORIES = ["Billing", "Technical", "HR", "General"]


def build_pipeline() -> Pipeline:
    """
    Construct scikit-learn Pipeline combining TF-IDF vectorization and Logistic Regression.
    
    TF-IDF Vectorizer settings:
    - stop_words="english": removes common non-informative English stop words.
    - ngram_range=(1, 2): captures single words (unigrams) and pairs (bigrams) like 'credit card', 'payment failed'.
    - sublinear_tf=True: applies sublinear scaling (1 + log(tf)) to reduce weight of high-frequency words.
    
    Logistic Regression settings:
    - C=5.0: provides balanced regularization strength suitable for small TF-IDF text features.
    - max_iter=1000: ensures solver convergence on sparse text features.
    - random_state=42: guarantees reproducible results across runs.
    """
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=5.0,
                max_iter=1000,
                random_state=42
            )
        )
    ])


def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load support tickets dataset and validate schema/categories.
    """
    df = pd.read_csv(csv_path)

    # Validate required columns
    required_cols = {"subject", "body", "category"}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV missing required columns: {required_cols - set(df.columns)}")

    # Check for invalid category labels
    invalid = set(df["category"].dropna().unique()) - set(VALID_CATEGORIES)
    if invalid:
        warnings.warn(f"Dataset contains unexpected category labels: {invalid}")

    return df


def train_and_evaluate(csv_path: str, model_output_path: str | None = None) -> dict:
    """
    Train the Logistic Regression classification pipeline on the dataset and evaluate performance.
    
    Returns a dictionary containing evaluation metrics, confusion matrix, and model pipeline.
    """
    df = load_dataset(csv_path)

    # Preprocess combined text feature
    X = [combine_and_preprocess(s, b) for s, b in zip(df["subject"], df["body"])]
    y = df["category"].astype(str).tolist()

    # Check small dataset warning
    is_small_dataset = len(df) < 100
    if is_small_dataset:
        print(f"\n[WARNING] Dataset contains only {len(df)} samples. Evaluation metrics may not be statistically production-ready.\n")

    # Stratified Train/Test Split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError as e:
        # Fallback if class counts are too small for stratification
        print(f"[NOTE] Stratified split failed ({e}). Falling back to non-stratified train/test split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    # Train model pipeline
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Predictions on test set
    y_pred = pipeline.predict(X_test)

    # Generate evaluation metrics
    unique_labels = sorted(list(set(y_train + y_test)))
    report_dict = classification_report(y_test, y_pred, labels=unique_labels, output_dict=True, zero_division=0)
    report_str = classification_report(y_test, y_pred, labels=unique_labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)

    # Calculate overall metrics
    metrics = {
        "accuracy": report_dict.get("accuracy", 0.0),
        "macro_precision": report_dict.get("macro avg", {}).get("precision", 0.0),
        "macro_recall": report_dict.get("macro avg", {}).get("recall", 0.0),
        "macro_f1": report_dict.get("macro avg", {}).get("f1-score", 0.0),
        "weighted_f1": report_dict.get("weighted avg", {}).get("f1-score", 0.0),
        "classification_report_str": report_str,
        "classification_report_dict": report_dict,
        "confusion_matrix": cm,
        "labels": unique_labels,
        "pipeline": pipeline,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "is_small_dataset": is_small_dataset
    }

    # Save model binary if path specified
    if model_output_path:
        save_model(pipeline, model_output_path)
        print(f"Model saved successfully to '{model_output_path}'")

    return metrics


def save_model(pipeline: Pipeline, filepath: str) -> None:
    """Save trained pipeline model to disk."""
    joblib.dump(pipeline, filepath)


def load_saved_model(filepath: str) -> Pipeline:
    """Load trained pipeline model from disk."""
    return joblib.load(filepath)
