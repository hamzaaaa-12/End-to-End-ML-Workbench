
import streamlit as st
import numpy as np
import cv2
import joblib
import tempfile

from pathlib import Path
from PIL import Image


# ============================================================
# 1. Model Loading
# ============================================================

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "image"
    / "color_histogram_knn.pkl"
)


@st.cache_resource
def load_model():
    """Load the saved KNN model and scaler."""

    artifacts = joblib.load(MODEL_PATH)

    return artifacts


# ============================================================
# 2. Feature Extraction
# ============================================================

def extract_color_histogram(image_path):
    """Extract RGB color histogram features."""

    img = cv2.imread(str(image_path))

    if img is None:
        raise ValueError("Could not read the uploaded image.")

    # BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize image
    img = cv2.resize(img, (128, 128))

    # Normalize pixel values
    img = img.astype(np.float32) / 255.0

    # Extract histogram for each channel
    hist_r = cv2.calcHist([img], [0], None, [32], [0, 1])
    hist_g = cv2.calcHist([img], [1], None, [32], [0, 1])
    hist_b = cv2.calcHist([img], [2], None, [32], [0, 1])

    # Combine histograms
    features = np.concatenate([
        hist_r.flatten(),
        hist_g.flatten(),
        hist_b.flatten()
    ])

    # Normalize histogram
    features = features / (features.sum() + 1e-7)

    return features.reshape(1, -1)


# ============================================================
# 3. Image Prediction
# ============================================================

def predict_image(image_path, artifacts=None):
    """Predict the class of one Cassava leaf image."""

    if artifacts is None:
        artifacts = load_model()

    features = extract_color_histogram(image_path)

    scaled_features = artifacts["scaler"].transform(features)

    model = artifacts["model"]

    predicted_class = model.predict(scaled_features)[0]

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_features)[0]
        confidence = float(np.max(probabilities))

    return predicted_class, confidence


# ============================================================
# 4. Page UI
# ============================================================

def render():

    st.markdown(
        '<div class="page-kicker">ML WORKSPACE</div>',
        unsafe_allow_html=True
    )

    st.title("Image Classification")

    st.markdown(
        '<div class="page-accent"></div>',
        unsafe_allow_html=True
    )

    st.write("Upload a Cassava leaf image to identify its disease.")

    st.markdown("---")

    # Image Upload
    uploaded_file = st.file_uploader(
        "Upload Cassava Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        # Display uploaded image
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                caption="Cassava Leaf",
                use_container_width=True
            )

        with col2:

            st.subheader("Prediction")

            if st.button(
                "Classify Image",
                use_container_width=True
            ):

                temp_path = None

                try:
                    with st.spinner("Analyzing image..."):

                        # Save uploaded image temporarily
                        with tempfile.NamedTemporaryFile(
                            suffix=".jpg",
                            delete=False
                        ) as temp_file:

                            temp_path = Path(temp_file.name)
                            image.save(temp_path, format="JPEG")

                        # Load model and predict
                        artifacts = load_model()

                        predicted_class, confidence = predict_image(
                            temp_path,
                            artifacts
                        )

                    # Display Result
                    display_class = str(predicted_class).replace(
                        "Cassava___", ""
                    ).replace("_", " ").title()

                    st.success("Prediction Completed!")

                    st.markdown("### Predicted Disease")

                    st.subheader(display_class)

                    if confidence is not None:

                        st.metric(
                            "Confidence",
                            f"{confidence * 100:.2f}%"
                        )

                        st.progress(confidence)

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

                finally:

                    # Remove temporary image
                    if temp_path is not None and temp_path.exists():
                        temp_path.unlink()

    else:

        st.info("Please upload a Cassava leaf image to get started.")
