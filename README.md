# AskAgri 🌱
### Smarter Insights. Better Agriculture.

AskAgri is a Streamlit-based machine learning application for agricultural data. It brings together three trained ML workflows in one interface:

1. **Numerical Prediction** — estimate crop yield from agricultural and environmental inputs.
2. **Image Classification** — classify cassava leaf images into disease categories.
3. **Text Classification** — classify English agricultural text according to its wheat-related label.

The application loads saved model artifacts. Model training and notebook experimentation are kept separate from the Streamlit interface.

---

## Table of Contents

- [Features](#features)
- [Machine Learning Workflows](#machine-learning-workflows)
  - [Numerical Prediction](#1-numerical-prediction)
  - [Image Classification](#2-image-classification)
  - [Text Classification](#3-text-classification)
- [Application Structure](#application-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Run the Application](#run-the-application)
- [Run the Notebooks](#run-the-notebooks)
- [Model Artifacts](#model-artifacts)
- [Notes and Limitations](#notes-and-limitations)

---

## Features

- Unified dark-mode Streamlit interface branded as **AskAgri**.
- Three separate application pages for numerical, image, and text predictions.
- Loads pre-trained models from the `models/` directory.
- Uses the same preprocessing logic expected by the saved pipelines.
- Keeps notebook experimentation separate from real-time prediction.

## Machine Learning Workflows

### 1. Numerical Prediction

**Goal:** Predict agricultural crop yield using the India Crop Yield Prediction dataset.

- **Dataset:** [India Crop Yield Prediction — Hugging Face](https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction)
- **Problem type:** Regression
- **Target:** `Yield`
- **Input features:**

| Feature | Description |
|---|---|
| `State` | Indian state |
| `Crop` | Crop type |
| `Season` | Growing season |
| `Area` | Cultivated area |
| `Production` | Crop production |
| `Annual_Rainfall` | Annual rainfall |
| `Fertilizer` | Fertilizer usage |
| `Pesticide` | Pesticide usage |

The `Year` column is excluded from the model input.

**Exploration and preprocessing in the notebook:**

- Dataset inspection, missing-value and duplicate checks.
- Categorical text normalization for `State`, `Crop`, and `Season`.
- Numerical distribution, skewness, boxplot, and correlation analysis.
- IQR-based outlier investigation and clipping in the exploratory workflow.
- The saved inference pipeline applies:
  - Median imputation and `StandardScaler` to numerical features.
  - Most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")` to categorical features.

**Models explored:**

- K-Nearest Neighbors Regressor (KNN).
- Linear Regression.

The notebook compares the models using MSE, RMSE, and R². The saved deployment artifact is a KNN regression pipeline with `n_neighbors=1`.

**Application inputs:** `State`, `Crop`, `Season`, `Area`, `Production`, `Annual_Rainfall`, `Fertilizer`, and `Pesticide`.

### 2. Image Classification

**Goal:** Classify cassava leaf images into five categories.

- **Dataset:** Cassava Leaf Disease Classification, using the `cassava_sampled` image-folder dataset included in the project's data workflow.
- **Total samples:** 1,500 images.
- **Classes:** 5 classes, 300 images per class.

| Class |
|---|
| `Cassava___bacterial_blight` |
| `Cassava___brown_streak_disease` |
| `Cassava___green_mottle` |
| `Cassava___healthy` |
| `Cassava___mosaic_disease` |

**Image preprocessing:**

- Read images with OpenCV.
- Convert BGR images to RGB.
- Resize images to `128 × 128`.
- Normalize pixel values to the `[0, 1]` range.
- Generate RGB and grayscale image representations.

**Feature extraction explored:**

- HOG (Histogram of Oriented Gradients) features.
- RGB color histograms: 32 bins per channel, producing a 96-dimensional feature vector.
- Color histogram features are normalized and scaled with `StandardScaler`.

**Models explored:**

- Logistic Regression.
- K-Nearest Neighbors (KNN).
- K-Means clustering as an unsupervised comparison.

The notebook uses a stratified split with 70% training, 15% validation, and 15% testing. The selected saved artifact is the color-histogram KNN model with `K=40`, together with its fitted scaler.

The notebook reports **32% validation accuracy** for the selected color-histogram KNN configuration. This result indicates that image classification performance is limited and should be considered when interpreting predictions.

**Application input:** An uploaded cassava leaf image (`JPG`, `JPEG`, or `PNG`).

### 3. Text Classification

**Goal:** Classify English agricultural text samples using their wheat-related labels.

- **Dataset:** [AMIS Agri Wheat — Hugging Face](https://huggingface.co/datasets/faodl/amis-agri-wheat)
- **Problem type:** Binary text classification
- **Text field:** `chunk_text`
- **Target field:** `label`

The source dataset contains multilingual text. The notebook detects and filters English text before model training. The final English subset reported in the notebook contains:

| Split | English samples |
|---|---:|
| Training | 588 |
| Validation | 135 |
| Testing | 149 |
| **Total** | **872** |

**Text preprocessing:**

- Convert text to lowercase.
- Remove HTML tags and URLs.
- Remove numbers.
- Remove punctuation and non-English alphabetic characters.
- Remove English stopwords.
- Remove extra whitespace.

**Feature extraction explored:**

- Bag of Words (BoW), using `CountVectorizer`.
- TF-IDF, using `TfidfVectorizer`.

**Models explored:**

- Logistic Regression.
- Linear Support Vector Machine (Linear SVM / `LinearSVC`).

Hyperparameters are compared using validation Macro F1. The notebook's recorded comparison selected **Logistic Regression with BoW**, with `C=0.1` and a validation Macro F1 score of approximately **0.9252**. The saved inference pipeline includes the text-cleaning transformer, `CountVectorizer`, and the selected classifier. It is fitted using the English training and validation samples combined.

**Application input:** English text entered by the user.

> The saved model returns the dataset's encoded class label. The GUI maps the numeric output to a readable category label. Confirm the dataset's label-to-name mapping before changing the displayed category names.



## Experiments and Results

The tables below summarize the experiment outputs stored in the project notebooks. Validation results are identified separately from test-set results. Where a notebook cell reuses a prediction variable from another experiment, the result is explicitly marked as unreliable rather than being attributed to the wrong model.

### 1. Numerical Prediction — Crop Yield Regression

**Split:** 80% training (13,920 rows) and 20% testing (3,480 rows), `random_state=42`.

The KNN search tested `n_neighbors` from 1 to 49. The notebook selected `K=1` based on the highest score in that search. The search loop uses the test set, so its score is a test-set result, not a validation score.

| Experiment | Configuration | Train MSE | Test MSE | Train RMSE | Test RMSE | Train R² | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|
| KNN — default | `KNeighborsRegressor()` (`K=5`) | — | 57,842.366 | — | 240.504 | — | 0.944 |
| KNN — tuned | `KNeighborsRegressor(n_neighbors=1)` | 512.027 | 43,070.163 | 22.628 | 207.534 | 0.999 | 0.959 |
| Linear Regression | `LinearRegression()` | 148,716.218 | 140,625.455 | 385.637 | 375.001 | 0.841 | 0.865 |

**Outcome:** KNN with `K=1` had the lowest test RMSE (207.534) and the highest test R² (0.959) among the compared regression models. It was selected and saved as `models/numerical/knn_best_model.pkl`.

> **Evaluation note:** the notebook selects K using test-set scores. The reported tuned KNN test metrics should therefore be treated as exploratory results rather than an unbiased final estimate. For a rigorous re-evaluation, select K using a validation set or cross-validation, then evaluate the chosen model once on a held-out test set.

### 2. Image Classification — Cassava Leaf Disease

**Dataset:** 1,500 images across five classes (300 images per class).  
**Split:** stratified 70% training, 15% validation, and 15% testing.  
**Image preprocessing:** resize to `128 × 128`, convert to RGB/grayscale as needed, and normalize pixel values.

| Experiment | Feature extraction | Model / configuration | Validation result | Test result |
|---|---|---|---:|---:|
| 1 | RGB Color Histogram (96 features) | Logistic Regression | Accuracy: 28.44% | Accuracy: 28.00% |
| 2 | RGB Color Histogram (96 features) | KNN, best `K=40` | **Accuracy: 32.00%** | Not reliably recorded for the selected `K=40` |
| 3 | HOG | Logistic Regression | Accuracy: 27.56% | Not reliably recorded |
| 4 | HOG | KNN, best `K=30` | Accuracy: 22.67% | Not recorded |
| 5 | RGB Color Histogram (96 features) | K-Means, 5 clusters | Accuracy: 28.89%; Silhouette: 0.1105 | Accuracy: 25.33%; Silhouette not reported |

**KNN search values:** `K = [3, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200]`.

**K-Means cluster-to-label mapping recorded in the notebook:**

| Cluster | Mapped training label |
|---:|---|
| 0 | `Cassava___bacterial_blight` |
| 1 | `Cassava___green_mottle` |
| 2 | `Cassava___mosaic_disease` |
| 3 | `Cassava___green_mottle` |
| 4 | `Cassava___bacterial_blight` |

**K-Means test classification report:**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Bacterial blight | 0.28 | 0.62 | 0.39 | 45 |
| Brown streak disease | 0.00 | 0.00 | 0.00 | 45 |
| Green mottle | 0.23 | 0.42 | 0.30 | 45 |
| Healthy | 0.00 | 0.00 | 0.00 | 45 |
| Mosaic disease | 0.23 | 0.22 | 0.22 | 45 |
| **Overall accuracy** |  |  | **25.33%** | **225** |
| **Macro average** | **0.15** | **0.25** | **0.18** | **225** |
| **Weighted average** | **0.15** | **0.25** | **0.18** | **225** |

**Outcome:** Color Histogram + KNN (`K=40`) achieved the highest recorded validation accuracy (32%) among the supervised image experiments and is the model saved for the GUI as `models/image/color_histogram_knn.pkl`.

> **Result-quality note:** the notebook's KNN test cell calls `color_knn`, which is the last model created by the search loop (`K=200`), not `best_color_knn` (`K=40`). The HOG Logistic Regression test cell also scores `color_lr` on color features instead of `hog_lr` on HOG features. Therefore, those cells do not provide valid test results for the selected KNN or HOG Logistic Regression experiments. They are marked as not reliably recorded above.

### 3. Text Classification — English Wheat-Related Text

**English subset:** 872 samples — 588 training, 135 validation, and 149 testing.  
**Text representations:** Bag of Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`).  
**Models:** Logistic Regression and Linear SVM (`LinearSVC`).  
**Tuning metric:** validation Macro F1.  
**Grid-search values:** `C = [0.01, 0.1, 1, 10, 100]`.

#### Vanilla experiments

| Experiment | Features | Test accuracy | Test Macro F1 | Notes |
|---|---|---:|---:|---|
| Logistic Regression | BoW | 89% | 0.89 | Classification report corresponds to the BoW LR predictions. |
| Logistic Regression | TF-IDF | 82% | 0.82 | Classification report corresponds to the TF-IDF LR predictions. |
| Linear SVM | BoW | Not reliably recorded | — | The report cell prints the earlier Logistic Regression BoW prediction variable. |
| Linear SVM | TF-IDF | Not reliably recorded | — | The report cell prints the earlier Logistic Regression TF-IDF prediction variable. |

#### Hyperparameter tuning — GridSearchCV

| Model | Features | Best `C` | Validation Macro F1 |
|---|---|---:|---:|
| Logistic Regression | BoW | 0.1 | **0.9252** |
| Logistic Regression | TF-IDF | 10 | 0.8645 |
| Linear SVM | BoW | 0.01 | 0.9020 |
| Linear SVM | TF-IDF | 1 | 0.8495 |

#### Selected model — test-set result

The notebook selected Logistic Regression with BoW and `C=0.1`.

| Metric | Class 0 | Class 1 | Overall / Average |
|---|---:|---:|---:|
| Precision | 0.91 | 0.88 | Macro: 0.89 |
| Recall | 0.88 | 0.90 | Macro: 0.89 |
| F1-score | 0.89 | 0.89 | Macro: 0.89 |
| Support | 77 | 72 | 149 |
| Accuracy | — | — | **89%** |

**Outcome:** Logistic Regression + BoW (`C=0.1`) achieved the highest validation Macro F1 (0.9252) among the tuned configurations and was selected for the saved text pipeline at `models/text/text_best_text_classification_pipeline.pkl`.

> **Result-quality note:** the notebook has separate final evaluation cells and a later final-pipeline save step. The test classification report above is the recorded report for the selected Logistic Regression model. The Linear SVM vanilla reports are not attributed to SVM because their output cells reference Logistic Regression prediction variables.

---

## Application Structure

The Streamlit application is organized into a shared entry point and separate page modules:

```text
AskAgri/
│
├── gui/
│   ├── app.py
│   └── pages/
│       ├── __init__.py
│       ├── numerical_page.py
│       ├── image_page.py
│       └── text_page.py
│
├── models/
│   ├── numerical/
│   │   └── knn_best_model.pkl
│   ├── image/
│   │   └── color_histogram_knn.pkl
│   └── text/
│       └── text_best_text_classification_pipeline.pkl
│
├── notebooks/
│   ├── numerical.ipynb
│   ├── img.ipynb
│   └── text.ipynb
│
├── reports/
│   ├── image/
│   ├── numerical/
│   └── text/
│
├── data/
│   ├── numerical/
│   ├── image/
│   └── text/
│
├── requirements.txt
└── README.md
```

The `data/` directory is shown as the expected local location for datasets; large datasets may be kept outside version control and downloaded from their source.

---

## Requirements

The project uses Python and the libraries listed in `requirements.txt`, including:

- Streamlit
- NumPy and Pandas
- Scikit-learn
- OpenCV
- scikit-image
- Matplotlib and Seaborn
- Joblib
- Hugging Face Datasets
- langdetect

The saved text pipeline may also require `dill` in environments where the serialized notebook-defined cleaning functions cannot be resolved with the standard pickle loader.

## Installation

1. Clone or download the repository.

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

3. Install the project dependencies:

```bash
pip install -r requirements.txt
```

4. If loading the saved text pipeline reports that `dill` is missing, install it:

```bash
pip install dill
```

5. Keep the saved model files in their corresponding `models/` subdirectories. The GUI loads these files using paths relative to the page modules.

## Run the Application

Run the following command from the repository root:

```bash
streamlit run gui/app.py
```

The application opens in your browser. Use the sidebar to switch between:

- Numerical Prediction
- Image Classification
- Text Classification

The GUI loads saved models for inference; it does not train models when a user makes a prediction.

## Run the Notebooks

The notebooks contain the data exploration, preprocessing, feature extraction, model comparison, and model-saving workflows.

| Notebook | Purpose |
|---|---|
| `notebooks/numerical.ipynb` | Crop-yield regression |
| `notebooks/img.ipynb` | Cassava leaf image classification |
| `notebooks/text.ipynb` | English agricultural text classification |

Before running a notebook:

1. Install the dependencies.
2. Download the relevant dataset from its source.
3. Place the data in the expected local directory, or update the notebook's data path.
4. Run the notebook cells in order.

The notebooks currently contain some machine-specific absolute paths. Update those paths to match your local environment before executing the data-loading or model-saving cells.

## Model Artifacts

| Artifact | Contents | Used by |
|---|---|---|
| `models/numerical/knn_best_model.pkl` | Scikit-learn preprocessing and KNN regression pipeline | Numerical Prediction |
| `models/image/color_histogram_knn.pkl` | Trained KNN classifier, fitted scaler, and selected `K` | Image Classification |
| `models/text/text_best_text_classification_pipeline.pkl` | Text cleaner, BoW vectorizer, and selected classifier | Text Classification |

Do not rename or move these files unless you also update the corresponding model paths in the GUI page modules.

## Notes and Limitations

- The image model's recorded validation accuracy is 32%; predictions should be interpreted cautiously. Improving image features, model selection, and evaluation is a possible next step.
- The text workflow uses only the English subset of the multilingual source dataset.
- Text labels are stored as encoded values in the trained model. Their human-readable names must follow the dataset's actual label mapping.
- The notebooks and GUI have different responsibilities: notebooks are for experimentation and training; the GUI is for inference using saved artifacts.
- Dataset files are not included in the model-only application structure by default. Download them from the linked sources when notebook execution is required.

---

## Project Identity

**AskAgri**  
*Smarter Insights. Better Agriculture.*
