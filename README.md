# Support Ticket Classification Tool

A complete, runnable machine learning pipeline built in Python to automatically classify customer support tickets into four target categories (**Billing, Technical, HR, General**), estimate prediction confidence, tag operational priority, and route uncertain predictions to human review.

---

## 1. Problem Statement

Modern customer support operations process hundreds or thousands of incoming tickets daily. Manually reading each ticket, determining its category, prioritizing urgent issues, and assigning it to the correct department causes delays, increases operational costs, and degrades customer experience.

This tool automates ticket classification and routing by combining **Natural Language Processing (NLP)** and **Machine Learning (Logistic Regression)**. Crucially, it incorporates a **safety mechanism via a confidence threshold**: low-confidence predictions are routed to human operators rather than blindly misrouted, striking a balance between automation and accuracy.

---

## 2. Architecture & Pipeline Overview

The support ticket classification pipeline flows logically from raw text input to automated routing or human review:

```text
Raw Ticket (Subject + Body)
        ↓
Text Preprocessing (Lowercasing, URL/Email removal, Noise stripping, Whitespace normalization)
        ↓
TF-IDF Vectorization (Unigrams + Bigrams, Sublinear TF)
        ↓
Logistic Regression Classifier (Multi-class probability output)
        ↓
Category + Confidence Score (Predict Proba)
        ↓
Confidence Threshold Filter (Default: 60.0%)
   ├── Confidence >= 60%  ──→  Auto-route to Category (e.g. Billing, Technical)
   └── Confidence <  60%  ──→  Needs Human Review (Preserves predicted category signal)
        ↓
Independent Priority Tagging (Rule-based: Urgent vs Normal)
```

---

## 3. Text Preprocessing

The preprocessing module (`src/preprocessing.py`) prepares raw text for numerical vectorization using five distinct steps:

1. **Lowercasing**: Standardizes case (e.g., `"Billing"` and `"billing"` are recognized as identical tokens).
2. **URL Removal**: Strips links (`http://`, `https://`, `www.`) which contain random query strings and noise.
3. **Email Address Removal**: Removes specific email addresses (`user@domain.com`) so personal email identifiers do not overfit as features.
4. **Punctuation & Noise Stripping**: Retains alphanumeric characters and spaces while replacing punctuation symbols with spaces. This preserves domain-critical alphanumeric terms like `"HTTP 500"`, `"W-2"`, `"401k"`, `"v2.4"`.
5. **Whitespace Normalization**: Collapses extra spaces, tabs, and newlines into a single clean space.
6. **Null & Missing Value Safety**: Safely handles missing `subject` or missing `body` values (`None`, `NaN`, empty string) by imputing empty strings and combining available fields smoothly.

---

## 4. Feature Representation: Why TF-IDF?

Machine Learning models cannot process raw natural language strings directly; text must be converted into numerical feature vectors.

### Why TF-IDF?
**TF-IDF (Term Frequency-Inverse Document Frequency)** is used instead of simple word counts or hard-coded keyword lists:
* **Term Frequency (TF)** measures how often a word occurs in a ticket.
* **Inverse Document Frequency (IDF)** penalizes words that appear commonly across all tickets (e.g., `"help"`, `"please"`, `"inquiry"`), ensuring that rare, domain-discriminative words (e.g., `"invoice"`, `"payroll"`, `"outage"`) receive higher numerical weight.

### Unigrams + Bigrams (`ngram_range=(1, 2)`)
Configuring `ngram_range=(1, 2)` captures both single words and two-word phrases:
* **Unigrams**: `"refund"`, `"server"`, `"salary"`, `"error"`
* **Bigrams**: `"credit card"`, `"payment failed"`, `"server error"`, `"paid time"`

This allows the model to learn contextually important phrases that carry distinct intent.

---

## 5. Model Selection: Why Logistic Regression?

We select **Logistic Regression** inside a scikit-learn `Pipeline`:

```python
Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
    ("classifier", LogisticRegression(C=5.0, max_iter=1000, random_state=42))
])
```

### Rationale
* **Fast & Lightweight**: Extremely fast training and near-instant inference (< 5 ms per ticket).
* **Effective on High-Dimensional Sparse Data**: TF-IDF vectors are high-dimensional and sparse; linear decision boundaries perform exceptionally well without heavy overfitting.
* **Calibrated Probability Output**: Through the softmax function (`predict_proba()`), Logistic Regression outputs probability distributions over all classes, enabling confidence thresholding.
* **Inexpensive**: Requires minimal CPU resources, ideal for production deployment without GPU hardware.

---

## 6. Model Evaluation Results

The model was trained and evaluated on `data/support_tickets.csv` using a 80/20 stratified train/test split.

### Empirical Evaluation Metrics

```text
Dataset Size: 64 samples (Train: 51, Test: 13)

Accuracy  : 100.00%
Precision : 100.00% (Macro Avg)
Recall    : 100.00% (Macro Avg)
F1-Score  : 100.00% (Macro Avg)
```

### Detailed Classification Report

```text
              precision    recall  f1-score   support

     Billing       1.00      1.00      1.00         3
     General       1.00      1.00      1.00         3
          HR       1.00      1.00      1.00         4
   Technical       1.00      1.00      1.00         3

    accuracy                           1.00        13
   macro avg       1.00      1.00      1.00        13
weighted avg       1.00      1.00      1.00        13
```

### Metric Definitions
* **Accuracy**: Percentage of all tickets classified correctly across all categories.
* **Precision**: Among tickets predicted as a category, how many actually belonged to it.
* **Recall**: Among tickets actually belonging to a category, how many the model identified.
* **F1-Score**: Harmonic mean balancing precision and recall into a single metric.

### Confusion Matrix

```text
Actual / Pred       Billing     General          HR   Technical
Billing                   3           0           0           0
General                   0           3           0           0
HR                        0           0           4           0
Technical                 0           0           0           3
```

#### How to Interpret the Confusion Matrix
Rows represent the actual true category; columns represent model predictions:
* Diagonal numbers (3, 3, 4, 3) indicate correct predictions.
* Off-diagonal numbers show misclassifications.
* **Example**: If row **Billing** had a value of `1` under column **Technical**, it would mean `1` actual Billing ticket was mistakenly predicted as Technical (e.g. an invoice issue mentioning a web checkout server crash).

> [!WARNING]
> **Dataset Size Warning**: The current dataset contains 64 samples. While evaluation results demonstrate 100% accuracy on this test set, small datasets are prone to sampling variance. This model serves as a functional baseline prototype, not a final production model.

---

## 7. Model Inference on 5 Unseen Sample Tickets

Running 5 new tickets (not present in the training set) through `src/main.py --unseen-only`:

```text
--- Ticket 1: Billing (Duplicate Charge) ---
Subject           : Double payment deduction on invoice #9012
Body              : I checked my bank statement today and saw two charges of $99 for the same monthly invoice. Please issue a refund for the extra deduction asap.
Predicted Category: Billing
Confidence        : 65.3% (0.6525)
Priority          : Urgent
Routing Decision  : Auto-route to Billing

--- Ticket 2: Technical (Server Error) ---
Subject           : Production API throwing 502 Bad Gateway
Body              : Our application servers are unable to reach the API endpoint. Getting HTTP 502 connection timeout error. Critical outage for production users!
Predicted Category: Technical
Confidence        : 60.7% (0.6071)
Priority          : Urgent
Routing Decision  : Auto-route to Technical

--- Ticket 3: HR (Leave Policy Inquiry) ---
Subject           : Parental leave policy and paid time off balance
Body              : Hi HR team, could you please send me the latest document on parental leave policy? Also wanting to confirm how many PTO days carry over into next year.
Predicted Category: HR
Confidence        : 66.5% (0.6652)
Priority          : Normal
Routing Decision  : Auto-route to HR

--- Ticket 4: General (Company Information) ---
Subject           : Inquiry about annual tech summit and press kit
Body              : Hello, I am interested in attending your upcoming annual tech summit. Where can I find the event schedule and download the press media kit?
Predicted Category: General
Confidence        : 44.0% (0.4403)
Priority          : Normal
Routing Decision  : Needs Human Review

--- Ticket 5: Ambiguous / Low-Confidence Ticket ---
Subject           : Quick question
Body              : Hey there, I need some help with my thing from last week. Can someone check it out?
Predicted Category: Billing
Confidence        : 34.1% (0.3407)
Priority          : Normal
Routing Decision  : Needs Human Review
```

---

## 8. Confidence Score & Human Review Fallback

Confidence is calculated using `model.predict_proba()`, which outputs the probability for each category.

* **Threshold**: Set to `CONFIDENCE_THRESHOLD = 0.60` (60.0%).
* **Auto-Routing**: Confidence $\ge 60\%$ $\rightarrow$ `Auto-route to <Category>`.
* **Human Review**: Confidence $< 60\%$ $\rightarrow$ `Needs Human Review`.

### Rationale
Preserving the predicted category while routing to human review (e.g. `Category: General, Confidence: 44.0%, Routing: Needs Human Review`) provides human agents with an initial recommendation without risking incorrect auto-assignment.

---

## 9. Rule-Based Priority Tagging

Priority classification is intentionally kept **independent** of ML category classification. High-priority operational issues (e.g. payment platform crash or critical outage) require immediate attention regardless of category.

Keywords monitored: `urgent`, `asap`, `critical`, `down`, `outage`, `not working`, `blocked`, `production down`.
* Any keyword present $\rightarrow$ `Priority: Urgent`
* No keyword present $\rightarrow$ `Priority: Normal`

---

## 10. Project Structure

```text
support-ticket-classifier/
│
├── data/
│   └── support_tickets.csv      # 64 labeled support tickets
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Text cleaning and combined preprocessing
│   ├── model.py                 # Pipeline construction, training, eval & joblib save/load
│   ├── classifier.py            # Real-time single-ticket classifier & priority tagger
│   └── main.py                  # CLI entry point (train, evaluate, 5 unseen tickets, interactive CLI)
├── tests/
│   └── test_classifier.py       # Pytest unit test suite
├── app.py                       # Streamlit web UI
├── conftest.py                  # Pytest configuration
├── requirements.txt             # Minimal dependencies
└── README.md                    # Technical documentation
```

---

## 11. Installation & Usage Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Unit Tests
```bash
python -m pytest tests/test_classifier.py
```

### Step 3: Run Model Training & Evaluation
```bash
python src/main.py --train-only
```

### Step 4: Run 5 Unseen Ticket Inference Demo
```bash
python src/main.py --unseen-only
```

### Step 5: Start Interactive CLI Live Demo
```bash
python src/main.py --cli-only
# Or run default full flow:
python src/main.py
```

### Step 6: Launch Optional Streamlit Web App
```bash
streamlit run app.py
```

---

## 12. Limitations & Future Improvements

### Limitations
1. **Dataset Size**: Small dataset (64 samples) used for prototype validation.
2. **Vocabulary Overlap**: Cross-domain tickets (e.g. "billing server bug") may yield lower confidence.
3. **Probability Calibration**: Raw `predict_proba` values from linear models can be uncalibrated under small sample sizes.

### Future Improvements
1. **Expanded Labeled Dataset**: Collect 5,000+ historical support tickets across enterprise categories.
2. **Cross-Validation & Hyperparameter Tuning**: Implement `GridSearchCV` for optimal ngram ranges and regularization parameters.
3. **Transformer Models**: Compare Logistic Regression baseline with fine-tuned DistilBERT / RoBERTa models for superior contextual understanding.
4. **Active Learning Feedback Loop**: Allow human review decisions to re-enter the training pipeline for continuous model improvement.
