
import cv2
import numpy as np

from skimage.feature import hog
import joblib
import numpy as np

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score
)

from src.image_preprocessing import (
    extract_color_histogram,
    extract_hog_features,
    preprocess_image
)



# ==========================================
# Image Configuration
# ==========================================

IMG_SIZE = (128, 128)


# ==========================================
# Image Preprocessing
# ==========================================

def preprocess_image(image_path):

    img = cv2.imread(str(image_path))

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    # BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize image
    img = cv2.resize(img, IMG_SIZE)

    # Normalize RGB image
    rgb_img = img.astype(np.float32) / 255.0

    # Convert RGB to Grayscale
    gray_img = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    # Normalize grayscale image
    gray_img = gray_img.astype(np.float32) / 255.0

    return rgb_img, gray_img


# ==========================================
# Process Dataset
# ==========================================

def process_dataset(dataframe):

    rgb_images = []
    gray_images = []
    labels = []

    for _, row in dataframe.iterrows():

        rgb_img, gray_img = preprocess_image(
            row["image_path"]
        )

        rgb_images.append(rgb_img)
        gray_images.append(gray_img)

        labels.append(row["label"])

    return (
        np.array(rgb_images),
        np.array(gray_images),
        np.array(labels)
    )


# ==========================================
# HOG Feature Extraction
# ==========================================

def extract_hog_features(images):

    features = []

    for img in images:

        hog_feature = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        features.append(hog_feature)

    return np.array(features)


# ==========================================
# Color Histogram Feature Extraction
# ==========================================

def extract_color_histogram(images):

    features = []

    for img in images:

        hist_r = cv2.calcHist(
            [img], [0], None, [32], [0, 1]
        )

        hist_g = cv2.calcHist(
            [img], [1], None, [32], [0, 1]
        )

        hist_b = cv2.calcHist(
            [img], [2], None, [32], [0, 1]
        )

        hist = np.concatenate([
            hist_r.flatten(),
            hist_g.flatten(),
            hist_b.flatten()
        ])

        # Normalize histogram
        hist = hist / (hist.sum() + 1e-7)

        features.append(hist)

    return np.array(features)





# ==========================================
# Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models" / "image"


# ==========================================
# Feature Extraction
# ==========================================

def extract_features(images, feature_type="color"):

    if feature_type == "color":

        return extract_color_histogram(images)

    elif feature_type == "hog":

        return extract_hog_features(images)

    else:

        raise ValueError(
            "feature_type must be 'color' or 'hog'"
        )


# ==========================================
# Feature Scaling
# ==========================================

def scale_features(X_train, X_val=None, X_test=None):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_val_scaled = None
    X_test_scaled = None

    if X_val is not None:
        X_val_scaled = scaler.transform(X_val)

    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)

    return (
        scaler,
        X_train_scaled,
        X_val_scaled,
        X_test_scaled
    )


# ==========================================
# Logistic Regression
# ==========================================

def train_logistic_regression(X_train, y_train):

    model = LogisticRegression(
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


# ==========================================
# KNN Hyperparameter Tuning
# ==========================================

def tune_knn(X_train, y_train, X_val, y_val):

    k_values = [
        3, 5, 10, 20, 30, 40, 50,
        60, 70, 80, 90, 100, 150, 200
    ]

    accuracy_scores = []

    for k in k_values:

        model = KNeighborsClassifier(
            n_neighbors=k
        )

        model.fit(X_train, y_train)

        accuracy = model.score(X_val, y_val)

        accuracy_scores.append(accuracy)

    best_index = np.argmax(accuracy_scores)

    best_k = k_values[best_index]
    best_accuracy = accuracy_scores[best_index]

    print("Best K:", best_k)
    print("Best Validation Accuracy:", best_accuracy)

    return best_k, best_accuracy


# ==========================================
# Train Best Color Histogram KNN
# ==========================================

def train_best_image_model(
    X_train_rgb,
    y_train,
    X_val_rgb,
    y_val
):

    # Extract color histogram features
    X_train = extract_features(
        X_train_rgb,
        feature_type="color"
    )

    X_val = extract_features(
        X_val_rgb,
        feature_type="color"
    )

    # Fit scaler on training data only
    scaler, X_train_scaled, X_val_scaled, _ = scale_features(
        X_train,
        X_val
    )

    # Find best K using validation data
    best_k, best_accuracy = tune_knn(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val
    )

    # Combine training and validation data
    X_train_final = np.concatenate([
        X_train,
        X_val
    ])

    y_train_final = np.concatenate([
        y_train,
        y_val
    ])

    # Fit final scaler on training + validation
    final_scaler = StandardScaler()

    X_train_final_scaled = final_scaler.fit_transform(
        X_train_final
    )

    # Train final KNN
    best_model = KNeighborsClassifier(
        n_neighbors=best_k
    )

    best_model.fit(
        X_train_final_scaled,
        y_train_final
    )

    print("\nFinal Image Model Trained Successfully!")

    print("Selected Model: Color Histogram + KNN")
    print("Best K:", best_k)
    print("Validation Accuracy:", best_accuracy)

    # Save all required artifacts
    artifacts = {
        "model": best_model,
        "scaler": final_scaler,
        "feature_type": "color",
        "image_size": (128, 128),
        "best_k": best_k
    }

    return artifacts


# ==========================================
# Model Evaluation
# ==========================================

def evaluate_image_model(artifacts, X_test_rgb, y_test):

    # Extract features
    X_test = extract_features(
        X_test_rgb,
        feature_type=artifacts["feature_type"]
    )

    # Apply saved scaler
    X_test_scaled = artifacts["scaler"].transform(
        X_test
    )

    # Predict
    predictions = artifacts["model"].predict(
        X_test_scaled
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("Test Accuracy:", accuracy)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    return predictions, accuracy


# ==========================================
# Save Model
# ==========================================

def save_image_model(
    artifacts,
    model_name="color_histogram_knn"
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = MODEL_DIR / f"{model_name}.pkl"

    joblib.dump(
        artifacts,
        model_path
    )

    print(f"Model saved successfully at: {model_path}")

    return model_path


# ==========================================
# Load Model
# ==========================================

def load_image_model(
    model_path=None
):

    if model_path is None:

        model_path = (
            MODEL_DIR / "color_histogram_knn.pkl"
        )

    artifacts = joblib.load(model_path)

    return artifacts


# ==========================================
# Predict Single Image
# ==========================================

def predict_image(image_path, artifacts):

    rgb_img, _ = preprocess_image(image_path)

    # Add batch dimension
    image_batch = np.expand_dims(
        rgb_img,
        axis=0
    )

    # Extract features
    features = extract_features(
        image_batch,
        feature_type=artifacts["feature_type"]
    )

    # Scale features
    features_scaled = artifacts["scaler"].transform(
        features
    )

    # Predict
    prediction = artifacts["model"].predict(
        features_scaled
    )

    return prediction[0]


# ==========================================
# K-Means Clustering
# ==========================================

def train_kmeans(X_train, n_clusters=5):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_train_scaled)

    return kmeans, scaler


def evaluate_kmeans(
    kmeans,
    scaler,
    X_val,
    y_train,
    train_clusters
):

    from collections import Counter

    X_val_scaled = scaler.transform(X_val)

    val_clusters = kmeans.predict(
        X_val_scaled
    )

    # Calculate Silhouette Score
    sil_score = silhouette_score(
        X_val_scaled,
        val_clusters
    )

    # Map each cluster to its most frequent training label
    cluster_label_mapping = {}

    for cluster_id in range(kmeans.n_clusters):

        labels_in_cluster = y_train[
            train_clusters == cluster_id
        ]

        if len(labels_in_cluster) > 0:

            cluster_label_mapping[cluster_id] = (
                Counter(labels_in_cluster).most_common(1)[0][0]
            )

    # Predict labels using cluster mapping
    predictions = np.array([
        cluster_label_mapping.get(cluster, None)
        for cluster in val_clusters
    ])

    accuracy = accuracy_score(
        y_val := np.asarray([]), predictions
    ) if False else None

    print("Silhouette Score:", sil_score)

    return cluster_label_mapping, val_clusters, sil_score
