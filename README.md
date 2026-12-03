<<<<<<< HEAD
# Automated Machine Learning Platform

An intermediate-level Streamlit application that performs dataset-independent machine learning workflows for structured CSV and XLSX data. It supports classification and regression without hardcoding dataset-specific columns or preprocessing rules.

## Key Features

- CSV and XLSX data ingestion with validation
- Dataset profiling, missing-value reports, duplicate detection, and target analysis
- Median/mean numerical imputation and categorical imputation
- Dynamic `ColumnTransformer` pipelines with scaling and one-hot encoding
- Binary, multiclass, and regression problem detection
- Classification and regression model selection
- Reproducible train/test splitting with stratification for classification
- Isolated model training and preprocessing leakage prevention
- Classification and regression metrics
- Optional limited `RandomizedSearchCV`
- Schema-aware prediction on unseen CSV/XLSX data
- Joblib pipeline export and JSON metadata download

## Workflow

1. **Upload** - load and validate a CSV or XLSX training dataset.
2. **Profile** - inspect types, quality, distributions, and select a target.
3. **Clean** - review and apply missing-value, duplicate, empty-column, and type cleaning.
4. **Configure** - configure preprocessing and select compatible algorithms.
5. **Train** - split data and train independent complete pipelines.
6. **Evaluate** - compare held-out test metrics and confusion matrices.
7. **Optimize** - optionally tune selected pipelines using training data and cross-validation.
8. **Predict** - validate and upload unseen data, then download predictions.
9. **Export** - download the best pipeline and its metadata.

Preprocessing is fitted only on training data or inside cross-validation folds. Unseen prediction data is never used to refit transformations or models.

## Technology Stack

- Python 3.12
- Streamlit
- Pandas and NumPy
- Scikit-learn
- SciPy
- XGBoost
- OpenPyXL
- Joblib
- Pytest

## Architecture

```text
AUTOML_PLATFORM/
├── app.py
├── PROJECT_REQUIREMENTS.md
├── README.md
├── requirements.txt
├── .gitignore
├── models/
├── modules/
│   ├── data_loader.py
│   ├── data_profiler.py
│   ├── data_cleaner.py
│   ├── preprocessor.py
│   ├── problem_detector.py
│   ├── model_selector.py
│   ├── model_trainer.py
│   ├── model_evaluator.py
│   ├── model_optimizer.py
│   ├── predictor.py
│   └── model_exporter.py
├── tests/
└── utils/
```

## Supported Algorithms

### Classification

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- KNN Classifier
- Gaussian Naive Bayes
- Support Vector Machine
- XGBoost Classifier

### Regression

- Linear Regression
- Ridge
- Lasso
- Decision Tree Regressor
- Random Forest Regressor
- KNN Regressor
- Support Vector Regressor
- XGBoost Regressor

XGBoost is optional at runtime. If it is unavailable, the UI reports the affected algorithm as unavailable.

## Evaluation Metrics

### Classification

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Binary or multiclass ROC-AUC where supported
- Confusion matrix

The primary classification ranking metric is macro F1-score.

### Regression

- Mean Absolute Error
- Mean Squared Error
- Root Mean Squared Error
- R-squared

The primary regression ranking metric is R-squared.

## Installation

Python 3.12 is recommended.

```bash
git clone <repository-url>
cd <repository-directory>
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Locally

From the project root:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Testing

Run the complete test suite:

```bash
python -m pytest tests/ -q
```

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub.
2. Sign in to Streamlit Community Cloud.
3. Create a new app.
4. Select the repository and branch.
5. Set the main file to `app.py`.
6. Select Python 3.12 if the deployment environment asks for a Python version.
7. Confirm that `requirements.txt` is detected at the repository root.
8. Use the included `.python-version` and `.streamlit/config.toml` for Python 3.12 and headless configuration.
9. Deploy and verify all workflow sections using a small non-sensitive CSV or XLSX file.

No secrets or environment variables are required for the core application.

## Input and Prediction Compatibility

- Training input: `.csv` or `.xlsx`
- Prediction input: `.csv` or `.xlsx`
- Prediction feature names must match the trained pipeline schema.
- Missing required features produce an actionable error.
- Extra prediction columns are ignored safely.
- Reordered prediction columns are restored to training feature order.
- Category values not seen during training are handled by the fitted one-hot encoder.

## Known Scope

The application is intended for structured tabular classification and regression. It does not include cloud storage, databases, authentication, real-time training, deep learning, or distributed processing.
=======
# automl-studio
An end-to-end AutoML platform for automated classification and regression using Python, Scikit-learn, and Streamlit.
>>>>>>> origin/main
