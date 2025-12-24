import streamlit as st
import joblib
import re

stop_words = {"a","an","the","and","or","is","are","was","were","to","of","in","for","on"}

TAG_RE = re.compile(r'<.*?>')
NON_ALPHA = re.compile(r'[^a-zA-Z]')

@st.cache_resource
def load_model():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, tfidf = load_model()

def clean_text(text):
    text = text.lower()
    text = TAG_RE.sub('', text)
    text = NON_ALPHA.sub(' ', text)
    text = text.split()
    text = [w for w in text if w not in stop_words]
    return ' '.join(text)

st.title("🎬 Movie Review Sentiment Analyzer")

review = st.text_area("Enter a movie review:")

if st.button("Analyze Sentiment"):
    cleaned = clean_text(review)
    vectorized = tfidf.transform([cleaned])

    proba = model.predict_proba(vectorized)[0]
    confidence = max(proba) * 100
    prediction = model.classes_[proba.argmax()]

    if prediction == "positive":
        st.success(f"😊 Positive Review ({confidence:.2f}% confidence)")
    else:
        st.error(f"😠 Negative Review ({confidence:.2f}% confidence)")

st.subheader("Common Positive Words")
st.image("positive_wc.png")