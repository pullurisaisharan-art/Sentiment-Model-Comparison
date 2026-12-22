from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_PATH = Path(__file__).with_name("sentiment_pipeline.joblib")

st.set_page_config(page_title="Week 4 Sentiment Comparison", layout="wide")


@st.cache_resource
def load_local_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_transformer():
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=MODEL_ID, device=-1)


def local_prediction(model, text):
    probabilities = model.predict_proba([text])[0]
    index = int(probabilities.argmax())
    label = int(model.classes_[index])
    return ("Positive" if label == 1 else "Negative"), float(probabilities[index])


def transformer_prediction(model, text):
    result = model(text, truncation=True, max_length=512)[0]
    return result["label"].title(), float(result["score"])


def show_prediction(label, confidence):
    st.write(f"**{label}**")
    st.metric("Model confidence", f"{confidence:.1%}")


st.title("IMDb Sentiment Analyzer")
st.write("Analyze reviews with the Week 2 model or compare it with DistilBERT.")
with st.expander("How it works"):
    st.write("The local model uses TF-IDF and logistic regression. DistilBERT "
             "uses a pretrained transformer. Each returns a sentiment and a confidence score.")

mode = st.radio("Choose a mode", ["Single Review", "Batch CSV", "Compare models"], horizontal=True)
examples = [
    "Choose your own text",
    "The acting was wonderful and the story kept me engaged.",
    "The plot was dull and the dialogue was painful.",
    "The movie was not bad at all.",
]

if mode in ("Single Review", "Compare models"):
    example = st.selectbox("Example review", examples)
    initial = "" if example == examples[0] else example
    text = st.text_area("Movie review", value=initial, key=f"review_{mode}_{example}")
    if st.button("Analyze", key=f"analyze_{mode}"):
        if len(text.split()) < 3:
            st.warning("Enter at least three words.")
        else:
            try:
                local = load_local_model()
                if mode == "Compare models":
                    with st.spinner("Loading DistilBERT and comparing predictions..."):
                        transformer = load_transformer()
                        local_result = local_prediction(local, text)
                        transformer_result = transformer_prediction(transformer, text)
                    left, right = st.columns(2)
                    with left:
                        st.subheader("TF-IDF + Logistic Regression")
                        show_prediction(*local_result)
                    with right:
                        st.subheader("DistilBERT")
                        show_prediction(*transformer_result)
                else:
                    show_prediction(*local_prediction(local, text))
            except Exception as error:
                st.error(f"Could not analyze the review. Check the model files and installation. {error}")

if mode == "Batch CSV":
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
            st.error(f"Could not read the CSV. {error}")
            st.stop()
        if df.empty:
            st.warning("The CSV has no rows.")
            st.stop()
        column = st.selectbox("Review column", df.columns)
        if st.button("Analyze CSV"):
            texts = df[column].fillna("").astype(str).str.strip()
            valid = texts.str.split().str.len().ge(3)
            results = df.copy()
            results["predicted_sentiment"] = "Skipped"
            results["confidence"] = float("nan")
            if valid.any():
                model = load_local_model()
                probabilities = model.predict_proba(texts[valid].tolist())
                indices = probabilities.argmax(axis=1)
                labels = model.classes_[indices]
                results.loc[valid, "predicted_sentiment"] = [
                    "Positive" if int(label) == 1 else "Negative" for label in labels
                ]
                results.loc[valid, "confidence"] = probabilities.max(axis=1)
            if not valid.all():
                st.warning("Blank reviews and reviews under three words were skipped.")
            st.dataframe(results, use_container_width=True)
            counts = results["predicted_sentiment"].value_counts().reindex(
                ["Positive", "Negative"], fill_value=0
            )
            st.subheader("Sentiment summary")
            st.bar_chart(counts.rename("Reviews"))
            st.download_button("Download predictions", results.to_csv(index=False),
                               "sentiment_results.csv", "text/csv")
