import streamlit as st
import pandas as pd
import re
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="TruthGuard AI",
    page_icon="🧠",
    layout="centered"
)


# -----------------------------------
# CUSTOM CSS
# -----------------------------------
st.markdown("""
<style>

html, body, [class*="css"]  {
    background-color: #0E1117;
    color: white;
    font-family: 'Segoe UI';
}

.title {
    text-align: center;
    font-size: 60px;
    font-weight: bold;
    background: linear-gradient(to right, #00FFAA, #00BFFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #BBBBBB;
    margin-bottom: 40px;
}

.stTextArea textarea {
    background-color: #1E1E1E;
    color: white;
    border-radius: 15px;
    border: 1px solid #333;
    font-size: 16px;
}

.stButton>button {
    background: linear-gradient(to right, #00FFAA, #00BFFF);
    color: black;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    padding: 12px;
    border: none;
    width: 100%;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.03);
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    background-color: #1E1E1E;
    margin-top: 20px;
    text-align: center;
}

.footer {
    text-align: center;
    margin-top: 50px;
    color: gray;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("🧠 TruthGuard AI")

st.sidebar.write("Fake News Detection System")

st.sidebar.markdown("---")

st.sidebar.info(
    """
This AI model analyzes news articles and predicts whether the content is:

✅ Real News  
🛑 Fake News
"""
)

st.sidebar.markdown("---")

st.sidebar.write("⚡ Built with:")
st.sidebar.write("- Python")
st.sidebar.write("- Streamlit")
st.sidebar.write("- NLP")
st.sidebar.write("- Machine Learning")


# -----------------------------------
# LOAD DATASET
# -----------------------------------
fake = pd.read_csv("datasets/Fake.csv")
true = pd.read_csv("datasets/True.csv")


# -----------------------------------
# LABELS
# -----------------------------------
fake["label"] = 0
true["label"] = 1


# -----------------------------------
# COMBINE DATA
# -----------------------------------
data = pd.concat([fake, true])

data = data.sample(frac=1)


# -----------------------------------
# CLEAN TEXT
# -----------------------------------
def clean_text(text):

    text = re.sub(r'[^a-zA-Z]', ' ', str(text))

    text = text.lower()

    return text


data["text"] = data["text"].apply(clean_text)


# -----------------------------------
# TF-IDF
# -----------------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

X = vectorizer.fit_transform(data["text"])

y = data["label"]


# -----------------------------------
# SPLIT
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------------
# MODEL
# -----------------------------------
model = LogisticRegression()

model.fit(X_train, y_train)


# -----------------------------------
# ACCURACY
# -----------------------------------
accuracy = model.score(X_test, y_test)


# -----------------------------------
# PREDICTION FUNCTION
# -----------------------------------
def predict_news(news):

    cleaned = clean_text(news)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)

    probability = model.predict_proba(vector)

    confidence = max(probability[0]) * 100

    if prediction[0] == 0:
        return "🛑 Fake News", confidence
    else:
        return "✅ Real News", confidence


# -----------------------------------
# MAIN UI
# -----------------------------------
st.markdown('<div class="title">TruthGuard AI</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">AI-Powered Fake News Detection System</div>',
    unsafe_allow_html=True
)


# METRICS
col1, col2 = st.columns(2)

col1.metric("📊 Model Accuracy", f"{accuracy*100:.2f}%")

col2.metric("📰 Dataset Size", f"{len(data)} Articles")


# TEXT INPUT
news_input = st.text_area(
    "📝 Enter News Article",
    height=250,
    placeholder="Paste full news article here..."
)


# BUTTON
if st.button("🔍 Analyze News"):

    if news_input.strip() != "":

        with st.spinner("🤖 AI is analyzing the news..."):

            time.sleep(2)

            result, confidence = predict_news(news_input)

        st.markdown(
            f"""
            <div class="result-box">
                <h2>{result}</h2>
                <h3>Confidence: {confidence:.2f}%</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(int(confidence))

    else:

        st.warning("⚠️ Please enter a news article.")


# FOOTER
st.markdown(
    '<div class="footer">🚀 Developed by Dhanuj Vardhan Goyal</div>',
    unsafe_allow_html=True
)