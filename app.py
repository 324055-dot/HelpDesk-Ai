
from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_FILE = Path(__file__).resolve().parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

EXPECTED_COLUMNS = {"request", "category"}


# ==================================================
# PROFESSIONAL UI STYLING
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Headings */
h1, h2, h3 {
    color: #172B4D;
    font-weight: 700;
}

/* Paragraph text */
p, label {
    color: #42526E;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #14213D;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Primary buttons */
.stButton > button {
    background: linear-gradient(90deg, #2563EB, #3B82F6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-weight: 600;
    min-height: 48px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1D4ED8;
    color: white;
    border: none;
}

/* Input boxes */
.stTextArea textarea {
    background-color: #FFFFFF;
    border: 1px solid #D8E1EF;
    border-radius: 12px;
    color: #172B4D;
    font-size: 16px;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(20, 33, 61, 0.04);
}

[data-testid="stMetricValue"] {
    color: #2563EB;
    font-weight: 700;
}

/* Cards */
.custom-card {
    background-color: #FFFFFF;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(20, 33, 61, 0.05);
    margin-bottom: 15px;
    min-height: 125px;
}

.card-title {
    color: #172B4D;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 8px;
}

.card-description {
    color: #64748B;
    font-size: 14px;
}

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #14213D, #2563EB);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #DBEAFE;
    font-size: 16px;
}

/* Result panel */
.result-card {
    background: #FFFFFF;
    border-left: 6px solid #2563EB;
    padding: 24px;
    border-radius: 12px;
    margin-top: 20px;
    box-shadow: 0 3px 12px rgba(20, 33, 61, 0.06);
}

.result-label {
    color: #64748B;
    font-size: 14px;
    font-weight: 600;
}

.result-category {
    color: #2563EB;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

/* Section divider */
hr {
    border-color: #E2E8F0;
    margin-top: 30px;
    margin-bottom: 30px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# DATA VALIDATION
# ==================================================

def load_and_validate_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "tickets.csv was not found. "
            "Please place it in the same folder as app.py."
        )

    try:
        df = pd.read_csv(DATA_FILE)

    except Exception:
        raise ValueError(
            "The CSV file could not be read. "
            "Please check its formatting."
        )

    if not EXPECTED_COLUMNS.issubset(df.columns):
        raise ValueError(
            "The CSV must contain request and category columns."
        )

    df = df[["request", "category"]].copy()

    if df.isnull().any().any():
        raise ValueError(
            "The dataset contains missing values."
        )

    for column in ["request", "category"]:

        df[column] = df[column].astype(str)

        if df[column].str.strip().eq("").any():
            raise ValueError(
                f"The {column} column contains blank values."
            )

    if len(df) != 90:
        raise ValueError(
            f"Expected 90 requests but found {len(df)}."
        )

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            "Incorrect category counts. Expected exactly "
            "30 Technology, 30 Billing, and 30 Account Access."
        )

    return df


# ==================================================
# MODEL TRAINING AND EVALUATION
# ==================================================

@st.cache_data(show_spinner="Training HelpDesk AI...")

def train_and_evaluate(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


# ==================================================
# APPLICATION
# ==================================================

def main():

    # Sidebar
    with st.sidebar:

        st.markdown("## 🎫 HelpDesk AI")

        st.markdown("---")

        st.markdown("### Navigation")

        st.markdown("""
        🏠 Dashboard

        🤖 AI Classifier

        📊 Model Performance

        💡 Examples

        ⚙️ How It Works
        """)

        st.markdown("---")

        st.markdown("### Project Information")

        st.write("**Model:** Logistic Regression")

        st.write("**Text Processing:** TF-IDF")

        st.write("**Training Data:** 90 fictional requests")

        st.write("**Categories:** 3")

        st.markdown("---")

        st.caption("Classroom AI Help Desk Prototype")

    # Hero
    st.markdown("""
    <div class="hero">
        <h1>HelpDesk AI</h1>
        <p>
            Intelligent support request classification.
            Quickly identify whether a customer needs
            Technology, Billing, or Account Access support.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Load dataset
    try:

        df = load_and_validate_data()

    except (FileNotFoundError, ValueError) as error:

        st.error(f"⚠️ {error}")

        st.stop()

    csv_contents = DATA_FILE.read_text(encoding="utf-8-sig")

    # Train model
    try:

        model, accuracy, test_examples = train_and_evaluate(
            csv_contents
        )

    except Exception as error:

        st.error(
            f"Unable to train the model. Please check your dataset. "
            f"Details: {error}"
        )

        st.stop()

    # ==================================================
    # DASHBOARD METRICS
    # ==================================================

    st.subheader("📊 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Requests", len(df))

    with col2:
        st.metric("Technology", 30)

    with col3:
        st.metric("Billing", 30)

    with col4:
        st.metric("Account Access", 30)

    st.markdown("<br>", unsafe_allow_html=True)

    # ==================================================
    # CATEGORY CARDS
    # ==================================================

    st.subheader("Support Categories")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="custom-card">
            <div class="card-title">💻 Technology</div>
            <div class="card-description">
                Computer problems, crashes, slow devices,
                and software issues.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="custom-card">
            <div class="card-title">💳 Billing</div>
            <div class="card-description">
                Unexpected charges, invoices,
                subscription payments, and refunds.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class="custom-card">
            <div class="card-title">🔐 Account Access</div>
            <div class="card-description">
                Forgotten passwords, login problems,
                verification, and account recovery.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ==================================================
    # CLASSIFICATION AREA
    # ==================================================

    st.subheader("🤖 AI Request Classifier")

    st.write(
        "Enter a customer support request below. "
        "The AI will predict the most appropriate category."
    )

    user_request = st.text_area(
        "Customer Support Request",
        height=160,
        placeholder=(
            "Example: My laptop keeps freezing whenever "
            "I open multiple applications..."
        ),
        key="user_request"
    )

    classify_button = st.button(
        "🔍 Classify Request",
        type="primary",
        use_container_width=True
    )

    if classify_button:

        if not user_request.strip():

            st.warning(
                "Please enter a support request before classifying."
            )

        else:

            prediction = model.predict(
                [user_request.strip()]
            )[0]

            category_icons = {
                "Technology": "💻",
                "Billing": "💳",
                "Account Access": "🔐"
            }

            icon = category_icons.get(prediction, "🎫")

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">
                    PREDICTED SUPPORT CATEGORY
                </div>
                <div class="result-category">
                    {icon} {prediction}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.info(
                "This prediction is based on patterns learned "
                "from the fictional training examples. "
                "Please review the result before taking action."
            )

    st.markdown("---")

    # ==================================================
    # MODEL PERFORMANCE
    # ==================================================

    st.subheader("📈 Model Performance")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Test Accuracy",
            f"{accuracy:.1%}"
        )

    with col2:

        st.metric(
            "Testing Examples",
            test_examples
        )

    st.progress(
        float(accuracy),
        text=f"Test accuracy: {accuracy:.1%}"
    )

    st.caption(
        "Accuracy measures performance on fictional test data "
        "that was not used during training. It does not measure "
        "confidence in an individual prediction."
    )

    st.markdown("---")

    # ==================================================
    # EXAMPLE REQUESTS
    # ==================================================

    st.subheader("💡 Try These Example Requests")

    examples = [
        (
            "💻 Technology",
            "My computer keeps crashing whenever I open an application."
        ),
        (
            "💳 Billing",
            "I was charged twice for my monthly subscription."
        ),
        (
            "🔐 Account Access",
            "I forgot my password and cannot sign in to my account."
        )
    ]

    for title, example in examples:

        with st.expander(title):

            st.write(example)

    st.markdown("---")

    # ==================================================
    # HOW IT WORKS
    # ==================================================

    st.subheader("⚙️ How It Works")

    with st.expander("Step 1: Dataset Loading"):

        st.write(
            "The application loads 90 fictional support requests "
            "from the existing tickets.csv file."
        )

    with st.expander("Step 2: Data Splitting"):

        st.write(
            "The dataset is split into 80% training data and "
            "20% testing data using stratified sampling."
        )

    with st.expander("Step 3: Text Processing"):

        st.write(
            "TF-IDF converts text into numerical features "
            "that the machine learning model can understand."
        )

    with st.expander("Step 4: Model Training"):

        st.write(
            "Logistic Regression learns patterns from the "
            "training requests and their assigned categories."
        )

    with st.expander("Step 5: Prediction"):

        st.write(
            "When a new request is entered, the model predicts "
            "Technology, Billing, or Account Access."
        )

    with st.expander("Step 6: Model Evaluation"):

        st.write(
            "The model is evaluated using the separate testing "
            "dataset to calculate test accuracy."
        )

    # ==================================================
    # DISCLAIMER AND FOOTER
    # ==================================================

    st.markdown("---")

    st.warning(
        "Classroom prototype trained on fictional examples. "
        "Predictions may be incorrect. Unrelated requests may still receive a category."
    )

    st.markdown("""
    <div class="footer">
        HelpDesk AI | Beginner Machine Learning Project
        <br>
        Built with Streamlit, Pandas, and Scikit-learn
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":
    main()
