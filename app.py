"""
Streamlit Web Interface for Support Ticket Classification Tool.

Run with:
    streamlit run app.py
"""


import os
import sys
import streamlit as st

# Add root directory to path for clean imports
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.model import train_and_evaluate, load_saved_model
from src.classifier import TicketClassifier, CONFIDENCE_THRESHOLD

DATA_PATH = os.path.join("data", "support_tickets.csv")
MODEL_PATH = "model.joblib"


@st.cache_resource
def get_classifier():
    """Load or train classifier pipeline cached across user sessions."""
    if os.path.exists(MODEL_PATH):
        try:
            pipeline = load_saved_model(MODEL_PATH)
            return TicketClassifier(pipeline, threshold=CONFIDENCE_THRESHOLD)
        except Exception:
            pass

    if os.path.exists(DATA_PATH):
        metrics = train_and_evaluate(DATA_PATH, MODEL_PATH)
        return TicketClassifier(metrics["pipeline"], threshold=CONFIDENCE_THRESHOLD)
    else:
        st.error(f"Dataset not found at '{DATA_PATH}'. Cannot train model.")
        st.stop()


def main():
    st.set_page_config(
        page_title="Support Ticket Classifier",
        page_icon="🎫",
        layout="wide"
    )

    st.title("🎫 Support Ticket Classification Tool")
    st.markdown(
        "Predict ticket category (**Billing, Technical, HR, General**), confidence score, "
        "priority, and routing decisions using **TF-IDF + Logistic Regression**."
    )

    classifier = get_classifier()

    # Sidebar threshold control
    st.sidebar.header("⚙️ Configuration")
    threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.30,
        max_value=0.95,
        value=CONFIDENCE_THRESHOLD,
        step=0.05,
        help="Predictions below this confidence threshold will be routed to 'Needs Human Review'."
    )
    classifier.threshold = threshold

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📌 Category Overview")
    st.sidebar.markdown("- **Billing**: Invoices, refunds, payment errors, card updates")
    st.sidebar.markdown("- **Technical**: Server errors, bugs, API timeouts, crashes")
    st.sidebar.markdown("- **HR**: PTO requests, benefits, W-2 forms, salary/payroll")
    st.sidebar.markdown("- **General**: Office hours, brand guidelines, general inquiries")

    # Sample tickets quick launcher
    st.markdown("### 💡 Quick Load Sample Tickets")
    col1, col2, col3, col4, col5 = st.columns(5)

    sample_subject = ""
    sample_body = ""

    if col1.button("💳 Billing"):
        sample_subject = "Duplicate charge on credit card statement"
        sample_body = "I noticed two identical payments of $49.99 on my Visa card for order #10293. Please issue a refund ASAP."

    if col2.button("🛠️ Technical"):
        sample_subject = "HTTP 500 server error on login endpoint"
        sample_body = "Users are receiving production server 500 error when clicking the sign in button. App is down!"

    if col3.button("👥 HR"):
        sample_subject = "How to request vacation PTO and W2 form"
        sample_body = "Could you explain the process to submit PTO requests in the portal? Also looking for W2 tax forms."

    if col4.button("ℹ️ General"):
        sample_subject = "Company office hours and media press kit"
        sample_body = "What are the operating hours for the San Francisco office location? Also where can I download brand guidelines?"

    if col5.button("❓ Ambiguous"):
        sample_subject = "Quick question about stuff"
        sample_body = "Hey, I need some help regarding the issue from yesterday."

    # Input Form
    st.markdown("---")
    with st.form("ticket_form"):
        subject_input = st.text_input("Ticket Subject", value=sample_subject, placeholder="e.g. Unable to update credit card details")
        body_input = st.text_area("Ticket Body", value=sample_body, placeholder="e.g. I received an error code 403 when submitting payment details...", height=120)
        submitted = st.form_submit_button("🔍 Classify Ticket", type="primary")

    if submitted or (sample_subject or sample_body):
        if not subject_input.strip() and not body_input.strip():
            st.warning("⚠️ Error: Ticket must contain a subject or body.")
        else:
            result = classifier.classify_ticket(subject_input, body_input)

            st.markdown("### 📊 Classification Output")

            # Metrics cards
            col_cat, col_conf, col_prio, col_rout = st.columns(4)

            with col_cat:
                st.metric("Predicted Category", result["category"])

            with col_conf:
                st.metric("Confidence Score", result["confidence_percentage"])

            with col_prio:
                prio = result["priority"]
                if prio == "Urgent":
                    st.metric("Priority", f"🔴 {prio}")
                else:
                    st.metric("Priority", f"🟢 {prio}")

            with col_rout:
                routing = result["routing"]
                if "Auto-route" in routing:
                    st.metric("Routing Decision", f"✅ {routing}")
                else:
                    st.metric("Routing Decision", f"⚠️ {routing}")

            # Structured detail json expander
            with st.expander("🔍 View Raw Result Payload"):
                st.json(result)


if __name__ == "__main__":
    main()
