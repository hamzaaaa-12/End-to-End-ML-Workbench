# India Crop Yield Prediction

## Project Overview

This project focuses on predicting agricultural crop yield in India using Machine Learning regression algorithms.

The goal is to predict crop yield based on different agricultural and environmental factors, such as cultivated area, production, rainfall, fertilizer, and pesticide usage.

## Dataset

- **Dataset Name:** India Crop Yield Prediction
- **Source:** [Hugging Face - India Crop Yield Prediction](https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction)
- **Target Variable:** `Yield`
- **Problem Type:** Regression

### Features

| Feature | Description |
|---|---|
| State | Indian state |
| Crop | Type of crop |
| Season | Crop season |
| Area | Cultivated area |
| Production | Crop production |
| Annual_Rainfall | Annual rainfall |
| Fertilizer | Fertilizer usage |
| Pesticide | Pesticide usage |

The `Year` column was removed during data preparation.

## Exploratory Data Analysis (EDA)

The following analysis was performed:

- Dataset inspection using `head()`, `info()`, and `describe()`.
- Checking missing values and duplicate records.
- Inspecting categorical columns.
- Analyzing numerical feature distributions using histograms.
- Checking skewness in numerical features.
- Detecting potential outliers using Boxplots.
- Exploring relationships between numerical features using correlation analysis.
- Standardizing categorical text values by removing extra spaces and converting text to lowercase.

## Data Preprocessing

The following preprocessing steps were applied:

### 1. Train-Test Split
- Training set: 80%
- Testing set: 20%
- `random_state=42`

### 2. Outlier Handling
The Interquartile Range (IQR) method was used to identify outliers in numerical features.

Values outside the IQR boundaries were clipped to the lower and upper limits calculated from the training data.

### 3. Encoding
`OneHotEncoder` was used to convert categorical features into numerical representations.

- `State`
- `Crop`
- `Season`

### 4. Feature Scaling
`StandardScaler` was applied to numerical features to standardize their scales.

## Machine Learning Models

Two regression algorithms were implemented and compared.

### 1. K-Nearest Neighbors (KNN) Regressor

- Trained an initial KNN model.
- Tuned the `n_neighbors` hyperparameter by testing values from 1 to 49.
- Selected the best value: **K = 1**.
- Evaluated the model on training and testing data.

### 2. Linear Regression

- Implemented Linear Regression as a baseline regression model.
- Trained the model using the preprocessed features.
- Evaluated its performance on training and testing data.

## Model Evaluation

The models were evaluated using the following regression metrics:

| Metric | Purpose |
|---|---|
| MSE | Measures the average squared prediction error |
| RMSE | Measures prediction error in the target variable's original unit |
| R² Score | Measures how well the model explains the variance in the target |

Both training and testing performance were calculated to compare model performance.

## Model Comparison

Linear Regression and KNN Regressor were compared using:

- Training MSE
- Testing MSE
- Training RMSE
- Testing RMSE
- Training R²
- Testing R²

The model with the lowest Testing RMSE was selected as the better-performing model according to this comparison.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Hugging Face Datasets
- Joblib

## Project Structure

```text
project/
│
├── data/
│   └── numerical/
│       └── india_crop_yield.csv
│
├── models/
│   └── knn_best_model.pkl
│
├── numerical.ipynb
│
└── README.md
```

## How to Run

1. Clone the repository.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn datasets joblib
```

3. Download or place the dataset in:

```text
data/numerical/india_crop_yield.csv
```

4. Open `numerical.ipynb`.
5. Run the notebook cells to perform EDA, preprocessing, model training, and evaluation.

## Conclusion

This project demonstrates an end-to-end regression workflow for crop yield prediction, starting from dataset exploration and preprocessing through model training, hyperparameter tuning, evaluation, and model comparison.

The project compares KNN Regressor and Linear Regression to identify which algorithm performs better on the crop yield prediction task.