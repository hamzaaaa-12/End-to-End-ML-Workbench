
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# ============================================================
# 1. Model Loading
# ============================================================

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "numerical"
    / "knn_best_model.pkl"
)


@st.cache_resource
def load_model():
    """Load the saved KNN Pipeline."""

    return joblib.load(MODEL_PATH)


# ============================================================
# 2. Get Categorical Options
# ============================================================

def get_categorical_options(model):
    """Extract categories from the trained OneHotEncoder."""

    preprocessor = model.named_steps["preprocessing"]

    categorical_pipeline = (
        preprocessor.named_transformers_["cat"]
    )

    encoder = categorical_pipeline.named_steps["encoder"]

    categories = encoder.categories_

    options = {
        "State": sorted(categories[0].tolist()),
        "Crop": sorted(categories[1].tolist()),
        "Season": sorted(categories[2].tolist())
    }

    return options


# ============================================================
# 3. Prediction Function
# ============================================================

def predict_yield(input_data, model):
    """Predict crop yield using the saved pipeline."""

    prediction = model.predict(input_data)

    return float(prediction[0])


# ============================================================
# 4. Page UI
# ============================================================

def render():

    # Page Header
    st.markdown(
        '<div class="page-kicker">ML WORKSPACE</div>',
        unsafe_allow_html=True
    )

    st.title("Numerical Prediction")

    st.markdown(
        '<div class="page-accent"></div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter agricultural information to predict crop yield."
    )

    st.markdown("---")

    # ========================================================
    # Load Model and Categories
    # ========================================================

    try:
        model = load_model()
        options = get_categorical_options(model)

    except Exception as error:
        st.error(f"Could not load model: {error}")
        return

    # ========================================================
    # Input Form
    # ========================================================

    st.subheader("Agricultural Information")

    with st.form("numerical_prediction_form"):

        # Numerical Features
        st.markdown("#### Numerical Features")

        col1, col2 = st.columns(2)

        with col1:

            area = st.number_input(
                "Area",
                min_value=0.0,
                value=1000.0,
                step=100.0
            )

            production = st.number_input(
                "Production",
                min_value=0.0,
                value=5000.0,
                step=100.0
            )

            annual_rainfall = st.number_input(
                "Annual Rainfall",
                min_value=0.0,
                value=1000.0,
                step=50.0
            )

        with col2:

            fertilizer = st.number_input(
                "Fertilizer",
                min_value=0.0,
                value=500.0,
                step=50.0
            )

            pesticide = st.number_input(
                "Pesticide",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

        st.markdown("---")

        # Categorical Features
        st.markdown("#### Categorical Features")

        col3, col4, col5 = st.columns(3)

        with col3:

            state = st.selectbox(
                "State",
                options=options["State"]
            )

        with col4:

            crop = st.selectbox(
                "Crop",
                options=options["Crop"]
            )

        with col5:

            season = st.selectbox(
                "Season",
                options=options["Season"]
            )

        st.markdown("---")

        # Submit Button
        submitted = st.form_submit_button(
            "Predict Crop Yield",
            use_container_width=True
        )

    # ========================================================
    # 5. Prediction Result
    # ========================================================

    if submitted:

        try:

            with st.spinner("Predicting crop yield..."):

                # Create Input DataFrame
                input_data = pd.DataFrame([{
                    "Area": area,
                    "Production": production,
                    "Annual_Rainfall": annual_rainfall,
                    "Fertilizer": fertilizer,
                    "Pesticide": pesticide,
                    "State": state,
                    "Crop": crop,
                    "Season": season
                }])

                # Make Prediction
                prediction = predict_yield(
                    input_data,
                    model
                )

            # Display Result
            st.markdown("---")

            st.subheader("Prediction Result")

            st.success("Prediction Completed Successfully!")

            st.metric(
                label="Predicted Crop Yield",
                value=f"{prediction:,.4f}"
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")
