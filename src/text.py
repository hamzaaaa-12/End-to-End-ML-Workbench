
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import os
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import CountVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.text_preprocessing import clean_texts


def clean_text(text):
    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Remove numbers
    text = re.sub(r'\d+', ' ', text)

    # Remove punctuation and special characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove stopwords
    words = text.split()
    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    # Remove extra whitespace
    return ' '.join(words)


def clean_texts(texts):
    return [clean_text(text) for text in texts]


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Model saving path
MODEL_PATH = PROJECT_ROOT / "models" / "text_best_text_classification_pipeline.pkl"


def select_best_classifier(lr_bow, svm_bow):

    if lr_bow.best_score_ >= svm_bow.best_score_:

        best_model_name = "Logistic Regression"
        best_params = lr_bow.best_params_

        best_classifier = LogisticRegression(
            max_iter=3000,
            random_state=42,
            **best_params
        )

    else:

        best_model_name = "Linear SVM"
        best_params = svm_bow.best_params_

        best_classifier = LinearSVC(
            max_iter=5000,
            random_state=42,
            **best_params
        )

    print("Best Model:", best_model_name)
    print("Best Parameters:", best_params)

    return best_classifier, best_model_name


def build_text_pipeline(classifier):

    pipeline = Pipeline([
        (
            "cleaning",
            FunctionTransformer(
                clean_texts,
                validate=False
            )
        ),

        (
            "vectorizer",
            CountVectorizer()
        ),

        (
            "classifier",
            classifier
        )
    ])

    return pipeline


def train_text_model(
    train_texts,
    val_texts,
    y_train,
    y_val,
    lr_bow,
    svm_bow
):

    # Select the best classifier
    best_classifier, best_model_name = select_best_classifier(
        lr_bow,
        svm_bow
    )

    # Build the final pipeline
    best_pipeline = build_text_pipeline(best_classifier)

    # Combine training and validation data
    X_train_final = pd.concat(
        [train_texts, val_texts],
        ignore_index=True
    )

    y_train_final = np.concatenate([
        y_train,
        y_val
    ])

    # Train the final model
    best_pipeline.fit(
        X_train_final,
        y_train_final
    )

    print("Final model trained successfully!")

    return best_pipeline, best_model_name


def save_text_model(
    model,
    model_path=MODEL_PATH
):

    model_path = Path(model_path)

    # Create models directory if it doesn't exist
    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the complete pipeline
    joblib.dump(model, model_path)

    print(f"Pipeline saved successfully at: {model_path}")
