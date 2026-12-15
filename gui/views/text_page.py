
import streamlit as st
import joblib
import dill
import re
import nltk

from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import FunctionTransformer
from nltk.corpus import stopwords


# ============================================================
# 1. English preprocessing
# ============================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]

    return ' '.join(words)


def clean_texts(texts):
    return [clean_text(text) for text in texts]


# ============================================================
# 2. Arabic preprocessing
# ============================================================

arabic_stop_words = None


def get_arabic_stop_words():
    global arabic_stop_words

    if arabic_stop_words is None:
        try:
            arabic_stop_words = set(stopwords.words('arabic'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            arabic_stop_words = set(stopwords.words('arabic'))

    return arabic_stop_words


def preprocessing_arabic(text):
    text = str(text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove Arabic diacritics
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)

    # Remove Tatweel
    text = text.replace('\u0640', '')

    # Normalize Arabic characters
    text = re.sub(r'[أإآٱ]', 'ا', text)
    text = re.sub(r'ى', 'ي', text)

    # Remove numbers and non-Arabic characters
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)

    # Remove extra whitespaces and stopwords
    words = text.split()
    words = [
        word for word in words
        if word not in get_arabic_stop_words()
    ]

    return " ".join(words)


def clean_arabic_batch(texts):
    return [preprocessing_arabic(text) for text in texts]


# ============================================================
# 3. Model paths
# ============================================================

TEXT_MODELS_DIR = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "text"
)

ENGLISH_MODEL_PATH = (
    TEXT_MODELS_DIR / "text_best_text_classification_pipeline.pkl"
)

ARABIC_MODEL_PATH = (
    TEXT_MODELS_DIR / "arabic_text_classification_pipeline.pkl"
)


# ============================================================
# 4. Model loading
# ============================================================

@st.cache_resource
def load_english_model():
    # Required because the saved English pipeline references __main__.
    import __main__

    __main__.clean_text = clean_text
    __main__.clean_texts = clean_texts

    return joblib.load(ENGLISH_MODEL_PATH)


@st.cache_resource
def load_arabic_model():
    # The saved notebook pipeline contains a FunctionTransformer whose
    # function was defined in the notebook's __main__ namespace.
    # Register the required names before deserialization for compatibility.
    import __main__
    import sys

    stop_words = get_arabic_stop_words()

    __main__.preprocessing_arabic = preprocessing_arabic
    __main__.clean_arabic_batch = clean_arabic_batch
    __main__.arabic_stop_words = stop_words

    current_module = sys.modules[__name__]
    current_module.preprocessing_arabic = preprocessing_arabic
    current_module.clean_arabic_batch = clean_arabic_batch
    current_module.arabic_stop_words = stop_words

    with open(ARABIC_MODEL_PATH, "rb") as model_file:
        model = dill.load(model_file)

    # Reuse current preprocessing while keeping the trained
    # CountVectorizer and classifier unchanged.
    model.steps[0] = (
        "cleaner",
        FunctionTransformer(clean_arabic_batch, validate=False)
    )

    return model


# ============================================================
# 5. Prediction and labels
# ============================================================

def predict_text(text, model):
    return model.predict([text])[0]


def map_label(predicted_class):
    label_mapping = {
        0: "Not Wheat-Related",
        1: "Wheat-Related"
    }

    try:
        return label_mapping.get(int(predicted_class), str(predicted_class))
    except (TypeError, ValueError):
        return str(predicted_class)


# ============================================================
# 6. Page UI
# ============================================================

def render():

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
        "Classify agricultural text using the English or Arabic model."
    )

    st.markdown("---")

    # Language selection
    language = st.radio(
        "Choose Text Language",
        options=["English", "العربية"],
        horizontal=True,
        key="text_language"
    )

    st.subheader("Text Input")

    input_text = st.text_area(
        "Enter your text" if language == "English" else "أدخل النص",
        height=220,
        placeholder=(
            "Type or paste your English text here..."
            if language == "English"
            else "اكتب أو الصق النص العربي هنا..."
        ),
        key="text_input"
    )

    st.caption(
        "The selected language determines which model and preprocessing are used."
    )

    if st.button("Classify Text", use_container_width=True):

        if not input_text.strip():
            st.warning(
                "Please enter some text first."
                if language == "English"
                else "من فضلك أدخل نصًا أولاً."
            )
            return

        try:
            with st.spinner(
                "Analyzing text..."
                if language == "English"
                else "جاري تحليل النص..."
            ):

                if language == "English":

                    if not clean_text(input_text).strip():
                        st.warning(
                            "The text contains no valid English words after cleaning."
                        )
                        return

                    model = load_english_model()

                else:

                    if not preprocessing_arabic(input_text).strip():
                        st.warning(
                            "النص لا يحتوي على كلمات عربية صالحة بعد المعالجة."
                        )
                        return

                    model = load_arabic_model()

                predicted_class = predict_text(input_text, model)
                predicted_label = map_label(predicted_class)

            st.markdown("---")
            st.subheader("Classification Result")

            st.success("Classification Completed Successfully!")

            arabic_label_mapping = {
                "Wheat-Related": "Wheat-Related",
                "Not Wheat-Related": "Not Wheat-Related"
            }

            display_label = arabic_label_mapping.get(
                predicted_label,
                predicted_label
            )

            st.markdown(f"## {display_label}")

        except FileNotFoundError as error:
            st.error(f"Model file not found: {error}")

        except LookupError:
            st.error(
                "NLTK stopwords are unavailable. Run: "
                "`python -c \"import nltk; nltk.download('stopwords')\"`"
            )

        except Exception as error:
            st.error(f"Classification failed: {error}")


# Allow Streamlit default multipage navigation to run this page directly.
if __name__ == "__main__":
    render()
