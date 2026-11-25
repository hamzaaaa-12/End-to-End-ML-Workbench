# Agriculture Intelligence – Machine Learning Project

An end-to-end Machine Learning project covering numerical regression, image classification, and text classification, integrated into a unified Streamlit application.

---

# 1. Project Development Rules

All team members must follow the same standards to ensure consistency, reproducibility, and smooth collaboration.

## 1.1 Development Environment

| Requirement | Standard |
|---|---|
| Programming Language | Python 3.11 |
| Environment Manager | Python `venv` |
| IDE | VS Code / PyCharm |
| Version Control | Git and GitHub |
| GUI Framework | Streamlit |
| Dependency Management | `requirements.txt` |

**Environment Rules:**

- Every team member must create an independent virtual environment.
- Never install project dependencies globally.
- Never commit the virtual environment to GitHub.
- All dependencies must be documented in the shared `requirements.txt`.
- Do not upgrade or change package versions without considering compatibility with the rest of the team.
- Use the same Python version across all development environments.

## 1.2 Environment Setup

Clone the repository:

```bash
git clone <REPOSITORY_URL>
cd ML-Project
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows – PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows – CMD:**

```cmd
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

To verify the environment:

```bash
python --version
pip list
```

## 1.3 Dependency Management Rules

- Use the shared `requirements.txt` as the source of truth.
- Before installing a new library, check whether it is already included.
- When adding a new dependency, inform the team and update the shared file.
- Avoid unnecessary package upgrades.
- Keep package versions compatible across all project components.

Update the requirements file when dependencies change:

```bash
pip freeze > requirements.txt
```

Only do this from the intended project environment, after checking the installed packages.

## 1.4 Coding Standards

All team members must follow these coding conventions:

1. Use descriptive variable and function names.
2. Follow Python naming conventions:
   - `snake_case` for variables and functions.
   - `PascalCase` for classes.
   - `UPPER_CASE` for constants.
3. Write reusable functions instead of repeating code.
4. Separate preprocessing, training, and evaluation logic.
5. Add comments where the implementation requires clarification.
6. Handle errors and invalid inputs appropriately.
7. Avoid unnecessary code duplication.
8. Do not use absolute local file paths.
9. Use relative paths or a shared project-root configuration.
10. Keep notebooks organized and executable from top to bottom.

## 1.5 Data Management Rules

- Always preserve the original raw datasets.
- Never overwrite or directly modify raw data.
- Store processed datasets separately.
- Keep data files in their corresponding directories.
- Do not upload large datasets to GitHub.
- Document dataset sources and download instructions.
- Never commit temporary files, cache files, or unnecessary generated outputs.
- Do not expose private credentials or access tokens.

## 1.6 Machine Learning Rules

These rules apply to all three Machine Learning tasks.

**Data Splitting**

- Every dataset must have Training, Validation, and Testing sets.
- A 70% / 15% / 15% split is the default starting point when no official split is provided.
- Use Stratified Splitting for classification tasks.
- Preserve official dataset splits when they are available and appropriate.

**Data Leakage Prevention**

- Fit preprocessing transformations using training data only.
- Never fit a scaler, encoder, vectorizer, or PCA using the test data.
- Use validation data for hyperparameter tuning.
- Never use test results to select or repeatedly improve models.
- Keep the test set isolated until final evaluation.

**Reproducibility**

Use a consistent random seed:

```python
RANDOM_STATE = 42
```

Apply it wherever applicable, including:

- Data splitting.
- Model initialization.
- Randomized algorithms.
- Experimental procedures.

**Model Evaluation**

- Evaluate every required model using the same data-splitting conditions.
- Use the appropriate evaluation metrics for each task.
- Save evaluation results and visualizations.
- Explain why a particular model performs better or worse.
- Report the final test results without using them for further tuning.

## 1.7 Git and GitHub Collaboration Rules

Every team member must contribute directly to the shared repository.

**Branching Strategy**

```text
main
develop
feature/numerical
feature/images
feature/text
feature/gui
```

| Branch | Responsibility |
|---|---|
| `main` | Stable final version |
| `develop` | Integration branch |
| `feature/numerical` | Numerical task |
| `feature/images` | Image task |
| `feature/text` | Text task |
| `feature/gui` | GUI development |

**Git Workflow**

1. Pull the latest changes before starting.
2. Work on the appropriate feature branch.
3. Commit changes frequently.
4. Push your branch regularly.
5. Create a Pull Request when your work is ready.
6. Review changes before merging into `develop`.
7. Merge tested and stable changes into `main`.

**Commit Message Convention**

Use descriptive commit messages:

```text
feat(numerical): add data preprocessing
feat(images): implement HOG extraction
feat(text): add TF-IDF vectorization
fix(gui): correct model loading
docs: update project documentation
test(numerical): add preprocessing tests
```

**Important:**

- Never work directly on `main`.
- Never overwrite another member's work without coordination.
- Do not commit large datasets or virtual environments.
- Every member must maintain their own contribution history.
- Do not leave all contributions until the final submission.

## 1.8 Academic Integrity

The project must follow the academic integrity requirements provided in the course guidelines.

**Not allowed:**

- Copying implementations from other teams or previous projects.
- Submitting online notebooks or code as original work.
- Using AI tools to write project code.
- Sharing project code with other teams.

**Allowed:**

- Using official documentation.
- Using course lectures and section notebooks.
- Asking the TA for assistance.
- Using AI tools to understand concepts and troubleshoot error messages, without generating submitted code.

Every team member must understand the implementation and be able to explain their contribution and the overall project during the discussion.

---

# 2. Project Overview

The project aims to solve three agricultural Machine Learning problems using different data modalities.

| Part | Problem | Task |
|---|---|---|
| A | Crop Yield Prediction | Numerical Regression |
| B | Cassava Leaf Disease Detection | Image Classification |
| C | Wheat-Related Text Detection | Text Classification |
| D | Unified Application | Streamlit GUI |

## Project Objectives

- Explore and clean real-world datasets.
- Apply appropriate preprocessing techniques.
- Convert images and text into numerical features.
- Implement and compare different Machine Learning algorithms.
- Tune hyperparameters using validation data.
- Evaluate models using appropriate performance metrics.
- Save trained models and use them for new predictions.
- Integrate all three tasks into a single application.

---

# 3. Dataset Details

## Part A – Numerical Regression

### India Crop Yield Prediction

**Source:** [Hugging Face – India Crop Yield Prediction](https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction)

**Objective:** Predict agricultural crop yield based on environmental conditions, agricultural resources, and crop information.

### Dataset Specifications

| Property | Details |
|---|---|
| Total Records | 21,750 |
| Time Range | 2000–2026 |
| States / UTs | 31 |
| Crop Types | 62 |
| Target Variable | Yield |
| Problem Type | Regression |

### Features

| Feature | Description | Type |
|---|---|---|
| Year | Crop year | Numerical |
| State | Indian state or territory | Categorical |
| Crop | Crop type | Categorical |
| Season | Growing season | Categorical |
| Area | Cultivated area | Numerical |
| Production | Total crop production | Numerical |
| Annual_Rainfall | Annual rainfall | Numerical |
| Fertilizer | Fertilizer usage | Numerical |
| Pesticide | Pesticide usage | Numerical |
| Yield | Crop yield | Target |

### Required Models

1. Linear Regression
2. KNN Regressor

### Preprocessing

- Missing value handling.
- Categorical encoding.
- Feature scaling.
- Outlier investigation.
- Feature correlation analysis.

### Evaluation Metrics

- MAE
- RMSE
- R² Score
- Predicted vs Actual Plot

### Important Considerations

- Investigate the mathematical relationship between Production, Area, and Yield.
- Avoid target leakage.
- Investigate the difference between historical and extrapolated records.
- Examine outliers and unrealistic values.

---

## Part B – Image Classification

### Cassava Leaf Disease Classification

**Source:** [Kaggle – Cassava Leaf Disease Classification](https://www.kaggle.com/datasets/nirmalsankalana/cassava-leaf-disease-classification)

**Objective:** Classify cassava leaf images according to their disease condition.

### Dataset Specifications

| Property | Details |
|---|---|
| Original Dataset | Approximately 21,367 images |
| Number of Classes | 5 |
| Data Type | Images |
| Problem Type | Multiclass Classification |

### Classification Classes

1. Cassava Bacterial Blight (CBB)
2. Cassava Brown Streak Disease (CBSD)
3. Cassava Green Mottle (CGM)
4. Cassava Mosaic Disease (CMD)
5. Healthy

### Required Models

1. Logistic Regression
2. KNN Classifier
3. K-Means Clustering

### Preprocessing

- Image resizing.
- Pixel normalization.
- Feature extraction.
- Class distribution analysis.
- Train/Validation/Test splitting.

### Feature Extraction

Possible techniques:

- HOG (Histogram of Oriented Gradients).
- Color Histograms.
- Flattened Raw Pixels.
- PCA (Principal Component Analysis).

### Evaluation Metrics

For Logistic Regression and KNN:

- Accuracy.
- Confusion Matrix.
- Precision per class.
- Recall per class.
- F1-score per class.

For K-Means:

- Cluster-to-label mapping.
- Accuracy after cluster mapping.
- Silhouette Score.

### Important Considerations

- Investigate class imbalance.
- Examine image dimensions and formats.
- Prevent images from the same source or duplicated images from leaking across splits.
- Apply identical preprocessing during training and prediction.

---

## Part C – Text Classification

### AMIS Agri Wheat

**Source:** [Hugging Face – AMIS Agri Wheat](https://huggingface.co/datasets/faodl/amis-agri-wheat)

**Objective:** Classify news text according to whether it is primarily related to the wheat commodity.

### Dataset Specifications

| Property | Details |
|---|---|
| Total Samples | 5,143 |
| Training Samples | 3,622 |
| Validation Samples | 759 |
| Testing Samples | 762 |
| Number of Classes | 2 |
| Problem Type | Binary Classification |

### Features

| Feature | Description |
|---|---|
| chunk_id | Unique text chunk identifier |
| id | Source article identifier |
| chunk_text | Extracted news text |
| label | Classification target |

### Target Classes

- `1`: Primarily about wheat.
- `0`: Not primarily about wheat.

### Required Models

1. Logistic Regression
2. Linear SVM

### Preprocessing

- Text cleaning.
- Lowercasing where appropriate.
- Removing punctuation and irrelevant content.
- Removing numbers where appropriate.
- Stopword removal.
- HTML tag removal if present.
- Text vectorization.

### Feature Extraction

- Bag of Words.
- TF-IDF.

The vocabulary size must be documented.

### Evaluation Metrics

- Accuracy.
- Confusion Matrix.
- Precision per class.
- Recall per class.
- F1-score per class.

### Important Considerations

- The dataset contains multilingual text.
- Investigate language distribution.
- Examine class balance.
- Investigate potential label noise.
- Preserve the official train, validation, and test splits.
- Avoid mixing chunks from the same source article across different splits.

---

# 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Image Processing | OpenCV, Pillow |
| Feature Extraction | HOG, PCA, TF-IDF |
| GUI | Streamlit |
| Development | VS Code, PyCharm, Jupyter |
| Version Control | Git, GitHub |

---

# 5. Repository Structure

```text
ML-Project/
│
├── data/
│   ├── numerical/
│   │   ├── raw/
│   │   └── processed/
│   ├── images/
│   │   ├── raw/
│   │   └── processed/
│   └── text/
│       ├── raw/
│       └── processed/
│
├── notebooks/
│   ├── numerical/
│   ├── images/
│   └── text/
│
├── src/
│   ├── numerical/
│   ├── images/
│   └── text/
│
├── models/
│   ├── numerical/
│   ├── images/
│   └── text/
│
├── reports/
│   ├── numerical/
│   ├── images/
│   └── text/
│
├── gui/
│   ├── app.py
│   ├── pages/
│   └── utils/
│
├── tests/
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# 6. GUI Requirements

The final application will use Streamlit and provide three prediction sections.

### Crop Yield Prediction

- Accept agricultural and environmental inputs.
- Load the saved regression model.
- Display the predicted crop yield.

### Cassava Disease Classification

- Allow users to upload an image.
- Apply the saved image preprocessing pipeline.
- Display the predicted disease class.

### Wheat Text Classification

- Accept user-provided text.
- Apply the saved text preprocessing and vectorization pipeline.
- Predict whether the text is related to wheat.

**Important:** The GUI must load saved models and preprocessing objects. Training must not happen inside the application.

Run the application:

```bash
streamlit run gui/app.py
```

---

# 7. Project Deliverables

The final repository must include:

- EDA and preprocessing notebooks.
- Source code for all required algorithms.
- Trained models and preprocessing objects.
- Hyperparameter tuning experiments.
- Evaluation metrics and visualizations.
- Model comparison reports.
- Unified Streamlit application.
- Final project report.
- Team contribution table.

---

# 8. Team Contributions

| Team Member | Responsibility |
|---|---|
| Member 1 | To be assigned |
| Member 2 | To be assigned |
| Member 3 | To be assigned |
| Member 4 | To be assigned |
| Member 5 | To be assigned |
| Member 6 | To be assigned |
| Member 7 | To be assigned |

Every member must maintain a consistent contribution history through Git commits and Pull Requests.

---

# 9. Project Progress

| Component | Status |
|---|---|
| Repository Setup | In Progress |
| Dataset Selection | Completed |
| Dataset Inspection | Pending |
| EDA | Pending |
| Preprocessing | Pending |
| Feature Extraction | Pending |
| Model Training | Pending |
| Hyperparameter Tuning | Pending |
| Model Evaluation | Pending |
| Model Comparison | Pending |
| Streamlit GUI | Pending |
| Final Report | Pending |

---

# 10. References

- [India Crop Yield Prediction – Hugging Face](https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction)
- [AMIS Agri Wheat – Hugging Face](https://huggingface.co/datasets/faodl/amis-agri-wheat)
- [Cassava Leaf Disease Classification – Kaggle](https://www.kaggle.com/datasets/nirmalsankalana/cassava-leaf-disease-classification)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Note:** This is the initial project documentation. Dataset statistics, preprocessing decisions, model configurations, experimental results, and team contributions will be updated as development progresses.
