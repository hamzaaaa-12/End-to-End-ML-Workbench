
import streamlit as st
import joblib
import pandas as pd
import re
import sys

from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ============================================================
# 1. Text Cleaning Functions
# ============================================================

def clean_text(text):
    """Clean text using the same preprocessing used during training."""

    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Remove numbers
    text = re.sub(r'\d+', ' ', text)

    # Remove punctuation and special characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove English stopwords
    words = text.split()
    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    # Remove extra spaces
    return ' '.join(words)


def clean_texts(texts):
    """Clean a list of texts."""

    return [clean_text(text) for text in texts]


# ============================================================
# 2. Model Path
# ============================================================

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "text"
    / "text_best_text_classification_pipeline.pkl"
)


# ============================================================
# 3. Model Loading
# ============================================================

@st.cache_resource
def load_model():

    # Make the saved FunctionTransformer functions
    # available when loading the pipeline.
    import __main__

    __main__.clean_text = clean_text
    __main__.clean_texts = clean_texts

    return joblib.load(MODEL_PATH)


# ============================================================
# 4. Prediction Function
# ============================================================

def predict_text(text, model):
    """Predict the category of an input text."""

    prediction = model.predict([text])[0]

    return prediction


# ============================================================
# 5. Page UI
# ============================================================

def render():

    # Page Header
    st.markdown(
        '<div class="page-kicker">ML WORKSPACE</div>',
        unsafe_allow_html=True
    )

    st.title("Text Classification")

    st.markdown(
        '<div class="page-accent"></div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter a text to classify it using the trained machine learning model."
    )

    st.markdown("---")

    # ========================================================
    # Text Input
    # ========================================================

    st.subheader("Text Input")

    input_text = st.text_area(
        "Enter your text",
        height=220,
        placeholder="Type or paste your text here..."
    )

    st.caption(
        "The model will automatically clean and process your text."
    )

    # ========================================================
    # Classification Button
    # ========================================================

    if st.button(
        "Classify Text",
        use_container_width=True
    ):

        if not input_text.strip():

            st.warning("Please enter some text first.")

        elif not clean_text(input_text).strip():

            st.warning(
                "The text contains no valid words after cleaning."
            )

        else:

            try:

                with st.spinner("Analyzing text..."):

                    model = load_model()

                    predicted_class = predict_text(
                        input_text,
                        model
                    )

                # =================================================
                # Display Result
                # =================================================

                st.markdown("---")

                st.subheader("Classification Result")

                st.success("Classification Completed Successfully!")

                label_mapping = {
                    0: "Not Wheat-Related",
                    1: "Wheat-Related"
                }

                predicted_label = label_mapping.get(
                    int(predicted_class),
                    str(predicted_class)
                )
                st.markdown(
                    f"## {predicted_label}"
                )

            except FileNotFoundError:

                st.error(
                    f"Model file not found: {MODEL_PATH}"
                )

            except Exception as error:

                st.error(
                    f"Classification failed: {error}"
                )
