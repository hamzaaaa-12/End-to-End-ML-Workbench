
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error, r2_score


# ==========================================
# Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models" / "numerical"


# ==========================================
# Features
# ==========================================

NUMERICAL_FEATURES = [
    "Area",
    "Production",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide"
]

CATEGORICAL_FEATURES = [
    "State",
    "Crop",
    "Season"
]

TARGET = "Yield"


# ==========================================
# Preprocessing Pipeline
# ==========================================

def build_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, NUMERICAL_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


# ==========================================
# Model Selection
# ==========================================

def build_model(model_name):

    if model_name == "knn":

        model = KNeighborsRegressor(
            n_neighbors=1
        )

    elif model_name == "linear_regression":

        model = LinearRegression()

    else:

        raise ValueError(
            "Model must be 'knn' or 'linear_regression'"
        )

    return model


# ==========================================
# Build Complete Pipeline
# ==========================================

def build_numerical_pipeline(model_name="knn"):

    pipeline = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("model", build_model(model_name))
    ])

    return pipeline


# ==========================================
# Evaluation
# ==========================================

def evaluate_model(model, X, y):

    predictions = model.predict(X)

    mse = mean_squared_error(y, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, predictions)

    metrics = {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

    return metrics


# ==========================================
# Model Training
# ==========================================

def train_numerical_model(df, model_name="knn"):

    # Separate features and target
    X = df.drop(
        columns=[TARGET, "Year"],
        errors="ignore"
    )

    y = df[TARGET]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Build pipeline
    model_pipeline = build_numerical_pipeline(model_name)

    # Train
    model_pipeline.fit(X_train, y_train)

    print(f"{model_name} trained successfully!")

    # Evaluate
    train_metrics = evaluate_model(
        model_pipeline,
        X_train,
        y_train
    )

    test_metrics = evaluate_model(
        model_pipeline,
        X_test,
        y_test
    )

    print("\n========= Training Metrics =========")
    for metric, value in train_metrics.items():
        print(f"{metric}: {value:.3f}")

    print("\n========= Testing Metrics =========")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.3f}")

    return model_pipeline, train_metrics, test_metrics


# ==========================================
# Save Model
# ==========================================

def save_numerical_model(
    model,
    model_name="knn_best_model"
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = MODEL_DIR / f"{model_name}.pkl"

    joblib.dump(model, model_path)

    print(f"\nModel saved successfully at: {model_path}")

    return model_path
