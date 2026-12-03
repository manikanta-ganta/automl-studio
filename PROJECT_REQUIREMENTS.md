# Project Requirements Document

## 1. Project Identification

| Item | Requirement |
|---|---|
| Project name | Automated Machine Learning Platform (AutoML) |
| Application type | Intermediate-level web application |
| Interface | Streamlit |
| Primary language | Python 3.12 |
| Supported tasks | Binary classification, multiclass classification, and regression |
| Supported training inputs | CSV and XLSX files containing structured tabular data |

## 2. Project Overview

Build an Automated Machine Learning application that accepts different structured datasets and automates the end-to-end machine learning workflow. The application must support classification and regression and provide a reusable, dataset-independent pipeline.

The implementation must not depend on fixed datasets, hardcoded column names, or predefined preprocessing instructions. All feature names, target names, feature types, and pipeline components must be discovered or selected dynamically from the uploaded data.

The application should guide a user through:

1. Uploading a dataset.
2. Selecting a target column.
3. Reviewing an automated data analysis.
4. Cleaning and preprocessing the data.
5. Confirming or correcting problem type detection.
6. Training and comparing suitable models.
7. Selecting and exporting the best-performing model.
8. Uploading unseen data and generating predictions.
9. Downloading model artifacts and prediction results.

## 3. Technology Stack

Use only the following relevant technologies and libraries:

| Purpose | Technology |
|---|---|
| Application language | Python 3.12 |
| Web interface | Streamlit |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Gradient boosting | XGBoost |
| Scientific utilities | SciPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Model serialization | Joblib |
| Testing | Pytest |
| Version control | Git and GitHub |

No unnecessary technologies or frameworks should be introduced. Dependencies must remain focused on application requirements and testing.

## 4. Core Objectives

The system shall:

- Accept compatible CSV and XLSX datasets.
- Analyze and clean data without modifying the original uploaded dataset.
- Automatically distinguish numerical and categorical features.
- Dynamically build a preprocessing pipeline for each dataset.
- Detect whether the target represents a classification or regression problem.
- Train multiple algorithms appropriate to the detected or confirmed problem type.
- Evaluate models using task-specific metrics.
- Compare models through a clear, consistently defined ranking process.
- Apply optional hyperparameter tuning without making it mandatory.
- Produce predictions for unseen data using the exact fitted preprocessing and model pipeline.
- Export a reusable complete pipeline and retain the required feature schema.
- Provide meaningful progress updates and errors through the Streamlit interface.

## 5. Functional Requirements

### 5.1 Module 1: Data Ingestion

#### Requirements

- The system shall accept CSV (`.csv`) and Excel (`.xlsx`) files.
- The system shall validate file extensions before attempting to load data.
- The system shall report unsupported file formats with a clear error message.
- The system shall detect and report empty files and datasets with no rows or no columns.
- The system shall handle duplicate column names without overwriting data or producing an ambiguous feature mapping.
- The system shall provide a unique internal feature-name mapping when duplicate column names are detected, or reject the upload with instructions to rename columns.
- The system shall display the dataset dimensions, including row count and column count.
- The system shall display a preview of the uploaded dataset.
- The original uploaded dataset shall remain unchanged during ingestion and cleaning.
- Loading failures shall preserve application stability and present a concise, actionable error.

#### Inputs

- Uploaded CSV or XLSX file.
- Optional target-column selection after successful loading.

#### Outputs

- Validated Pandas DataFrame.
- Dataset dimensions.
- Dataset preview.
- File validation and loading messages.

### 5.2 Module 2: Data Profiling

#### Requirements

- The system shall identify numerical and categorical columns using data types and available metadata.
- The system shall detect missing values by column.
- The system shall detect duplicate records.
- The system shall display descriptive statistics for numerical columns.
- The system shall display unique-value counts for relevant columns.
- The system shall display class distribution for candidate classification targets.
- The system shall generate a dataset summary containing, at minimum:
  - Row count.
  - Column count.
  - Numerical column names.
  - Categorical column names.
  - Missing-value counts and percentages.
  - Duplicate-row count.
  - Target candidate information, when selected.
- The system shall identify columns that may contain inconsistent data types.
- Profiling shall be read-only and shall not alter the uploaded dataset.

#### Outputs

- Numerical and categorical column lists.
- Missing-value report.
- Duplicate-row report.
- Descriptive statistics.
- Unique-value and class-distribution summaries.
- Human-readable dataset summary.

### 5.3 Module 3: Automated Data Cleaning

#### Requirements

- The system shall create a cleaned copy of the dataset.
- The system shall never silently modify the original uploaded dataset.
- The system shall handle missing numerical values using a suitable imputation strategy.
- The system shall handle missing categorical values using a suitable imputation strategy.
- The system shall identify duplicate records.
- Duplicate record removal shall be optional and shall require an explicit workflow action or confirmed default behavior.
- The system shall identify invalid or inconsistent data types.
- The system shall report each cleaning operation that is applied.
- The system shall report the before-and-after dimensions and missing-value counts.
- Cleaning actions shall be applicable independently of dataset-specific column names.
- The system shall separate cleaning operations from fitted ML preprocessing.
- The system shall preserve the target column and shall not impute or modify it as a feature without an explicit, documented rule.

#### Recommended Cleaning Rules

- Numerical missing values: median imputation where appropriate.
- Categorical missing values: most-frequent or explicit missing-category imputation.
- Duplicate rows: report and optionally remove exact duplicates.
- Type inconsistencies: report values that cannot be converted; do not convert silently.
- Infinite numeric values: identify and handle as invalid values before model training.

#### Outputs

- Cleaned copy of the dataset.
- Cleaning-operation report.
- Remaining missing-value report.
- Duplicate-row report.
- User-visible warning or error information.

### 5.4 Module 4: Automated Preprocessing

#### Requirements

- The system shall use a Scikit-learn `ColumnTransformer`.
- The system shall use Scikit-learn `Pipeline` objects for end-to-end transformation and modeling.
- The system shall apply `SimpleImputer` to features with missing values.
- The system shall apply `StandardScaler` where appropriate for numerical features.
- The system shall apply `OneHotEncoder` to categorical features.
- The encoder shall be configured to ignore unseen categories safely during prediction.
- The system shall fit preprocessing transformations only on training data.
- The system shall prevent data leakage through train/test splitting and pipeline usage.
- The system shall preserve feature order and feature names required for prediction.
- The system shall dynamically identify numerical and categorical columns.
- The system shall support compatible numeric, string, and categorical Python/Pandas types.
- The system shall provide an explicit fallback or validation error if a column type cannot be handled safely.

#### Pipeline Requirements

- Numerical and categorical transformers shall be defined separately.
- Preprocessing shall be combined with model fitting in the same pipeline.
- All exported complete pipelines shall include preprocessing and the fitted model.
- The pipeline shall not contain a reference to the original uploaded file path.

### 5.5 Module 5: Problem Type Detection

#### Requirements

- The system shall support classification and regression.
- The system shall detect problem type using:
  - Target data type.
  - Target cardinality.
  - Target value distribution.
  - An evaluation of whether the target is continuous or discrete.
  - Optional user confirmation.
- The system shall not assume that every integer target represents a regression problem.
- The system shall allow a user to manually select classification or regression when detection is ambiguous.
- The system shall detect binary or multiclass classification where applicable.
- The system shall display detection evidence and a confidence or ambiguity warning.
- The system shall use the confirmed problem type to restrict model and metric selection.

#### Detection Guidance

- Continuous floating-point targets should normally indicate regression.
- Low-cardinality targets may indicate classification.
- Integer targets must be evaluated by cardinality and distribution, not type alone.
- High-cardinality discrete targets may require manual review and should not be classified without warning.
- Boolean targets should normally indicate binary classification.

### 5.6 Module 6: Model Selection

#### Requirements

- The system shall dynamically select appropriate algorithms according to the confirmed problem type.
- The system shall train algorithms using reusable functions rather than dataset-specific code.
- The system shall expose a clear list of available algorithms before training.
- The system shall permit users to train all suitable algorithms or a selected subset.

#### Classification Algorithms

The system shall support:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- KNN Classifier
- Gaussian Naive Bayes
- Support Vector Machine classifier
- XGBoost Classifier

#### Regression Algorithms

The system shall support:

- Linear Regression
- Ridge
- Lasso
- Decision Tree Regressor
- Random Forest Regressor
- KNN Regressor
- Support Vector Regressor
- XGBoost Regressor

#### General Model Requirements

- Models shall use random seeds where supported for reproducibility.
- Default hyperparameters shall be safe and computationally reasonable.
- Model failures shall be isolated and reported without preventing the remaining models from training.
- Each model shall be stored with its fitted pipeline and evaluation results.

### 5.7 Module 7: Model Evaluation

#### Requirements

- The system shall evaluate models on an appropriate held-out test set.
- The system shall compare all successfully trained models using task-specific metrics.
- The system shall not select a model using accuracy alone.
- The system shall support class labels and binary/multiclass classification.

#### Classification Metrics

The system shall calculate:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC where applicable
- Confusion matrix

Precision, recall, and F1-score shall use an explicitly documented averaging strategy for multiclass problems. Macro averaging should be available as a default unless user configuration determines otherwise.

Where class probabilities are available, ROC-AUC shall be calculated:

- For binary classification using the positive-class probability.
- For multiclass classification using an appropriate supported multiclass strategy.
- Where probabilities are unavailable, ROC-AUC shall be omitted or marked unavailable.

#### Regression Metrics

The system shall calculate:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

#### Model Comparison

- The system shall display a sortable comparison table.
- The system shall provide visual comparisons through appropriate charts.
- The system shall identify which metric was used for ranking.
- Lower is better for MAE, MSE, and RMSE.
- Higher is better for R² and the supported classification metrics.
- The system shall provide a clear default ranking metric:
  - Classification: F1-score for general imbalanced-aware comparison.
  - Regression: R².
- The system shall warn users if the dataset size or class balance makes an evaluation unreliable.
- The system shall optionally display cross-validation results when practical.

#### Confusion Matrix

- The system shall display a labeled confusion matrix.
- It shall handle binary and multiclass target labels.
- It shall use the same label set supported by the fitted encoder/model pipeline.

### 5.8 Module 8: Model Optimization

#### Requirements

- Hyperparameter optimization shall be optional.
- The system shall support `GridSearchCV` or `RandomizedSearchCV`.
- Parameter grids shall be small and computationally manageable by default.
- The system shall expose search strategy, cross-validation folds, and candidate scope.
- The system shall tune only selected models.
- Tuning shall use the same preprocessing pipeline fitted only within cross-validation folds.
- The system shall store and display the best parameters and best cross-validation score.
- Optimization shall not be run by default if it is not explicitly enabled.
- The system shall produce a clear warning if the dataset size or available workload makes tuning impractical.

### 5.9 Module 9: Prediction

#### Requirements

- The system shall accept unseen datasets in CSV or XLSX format.
- The system shall validate unseen data against the stored training feature schema.
- Required feature columns shall be identified precisely.
- Unexpected feature columns shall be reported and, if safe, ignored or rejected according to documented behavior.
- Missing required feature columns shall prevent prediction and produce an actionable error.
- The system shall reuse the exact fitted preprocessing and model pipeline.
- The system shall not refit preprocessing or model components on unseen data.
- The system shall generate predictions using the selected or exported complete pipeline.
- The system shall support downloading prediction results as CSV.
- For classification, the system shall provide probability scores where the underlying model supports them.
- The system shall retain the original unseen input columns in downloadable results and append the prediction columns.

#### Prediction Output

The prediction output shall include:

- Original compatible input columns.
- `prediction` column.
- Optional `probability` or per-class probability columns.
- Any validation warning or missing-column notice.

### 5.10 Module 10: Model Export

#### Requirements

- The system shall save the complete fitted pipeline using Joblib.
- The complete export shall include:
  - Fitted preprocessing components.
  - Fitted model.
  - Feature schema.
  - Target name.
  - Problem type.
  - Classification or regression metadata.
  - Export format or application version when practical.
- The system shall allow the user to download the `.joblib` model artifact.
- The feature schema shall be preserved for future prediction compatibility checks.
- The system shall not export a state that depends on the source dataset file path.
- Reloaded exported pipelines shall accept compatible feature DataFrames.

## 6. Application Interface

The application shall provide a clean, modern Streamlit interface.

### Suggested Pages

1. Home / Dashboard
2. Dataset Upload
3. Data Profiling
4. Data Cleaning
5. Model Training
6. Model Evaluation
7. Prediction
8. Model Download

The page layout is a requirement suggestion, not a requirement for page names or routing implementation details.

### Interface Requirements

- The interface shall display progress clearly.
- The interface shall display useful success, warning, and error messages.
- Validation failures shall not crash the application.
- Actions shall be disabled or explained when prerequisite steps are incomplete.
- Large datasets shall not cause the interface to render excessive raw output.
- Data previews and charts shall be limited to manageable display sizes.
- The interface shall clearly identify the active dataset, target, and problem type.
- Download controls shall appear only after the corresponding artifact is available.
- The interface shall avoid exposing internal implementation exceptions to end users.

## 7. Project Architecture

The implementation shall use a modular architecture similar to the following structure:

```text
AUTOML_PLATFORM/
├── app.py
├── modules/
│   ├── data_loader.py
│   ├── data_profiler.py
│   ├── data_cleaner.py
│   ├── preprocessor.py
│   ├── problem_detector.py
│   ├── model_selector.py
│   ├── model_trainer.py
│   ├── evaluator.py
│   ├── optimizer.py
│   └── predictor.py
├── utils/
│   └── helpers.py
├── models/
├── tests/
├── requirements.txt
├── README.md
└── PROJECT_REQUIREMENTS.md
```

### 7.1 Module Responsibilities

| Module | Responsibility |
|---|---|
| `data_loader.py` | Validate, load, and preview CSV/XLSX datasets; reject or normalize duplicate column names safely |
| `data_profiler.py` | Analyze types, missing values, duplicates, statistics, distributions, and dataset summaries |
| `data_cleaner.py` | Create cleaned copies and report/remediate supported missing-value and duplicate issues |
| `preprocessor.py` | Define dynamic numerical/categorical preprocessing and complete pipeline construction |
| `problem_detector.py` | Infer, explain, and allow confirmation or correction of classification/regression type |
| `model_selector.py` | Define the task-specific model registry and reusable parameter defaults |
| `model_trainer.py` | Split data, train dynamic model pipelines, and isolate model-level failures |
| `evaluator.py` | Calculate metrics, confusion matrices, and model comparison results |
| `optimizer.py` | Optionally tune selected models using GridSearchCV or RandomizedSearchCV |
| `predictor.py` | Validate unseen data and generate predictions using exported pipelines |
| `helpers.py` | Provide shared validation, formatting, serialization, and utility operations |
| `app.py` | Coordinate Streamlit navigation and call modular functionality |

Each module shall have a clearly defined, cohesive responsibility. Shared functionality shall be placed in utility functions rather than duplicated across modules.

## 8. Non-Functional Requirements

### 8.1 Dataset Independence

- The application shall work for different compatible structured datasets without source-code changes.
- No dataset-specific or feature-specific names shall be hardcoded.
- Target selection and feature discovery shall be runtime operations.
- Supported changes may include differing row counts, feature counts, types, category levels, and target distributions.

### 8.2 Reusability and Maintainability

- Functions shall be reusable and testable.
- The application shall avoid unnecessary code duplication.
- Public utility and module interfaces shall be clear and documented with docstrings or type hints.
- Configuration values shall be separated from dataset-dependent logic where practical.
- Intermediate-level implementation patterns shall be preferred over unnecessary abstraction.

### 8.3 Data Leakage Prevention

- The train/test split shall occur before preprocessing.
- Preprocessing components shall be fitted only on training data.
- Cross-validation shall fit preprocessing within each training fold.
- The target column shall not be included in the feature matrix.
- Unseen prediction data shall not be used to fit any transformation or model.

### 8.4 Error Handling

- Invalid files shall not crash the application.
- Invalid target selections shall be rejected with clear explanations.
- Missing features in prediction input shall be detected before inference.
- Training failures shall identify the affected model and preserve other results.
- Internal technical exceptions shall be handled or logged while the user receives concise guidance.

### 8.5 Performance and Resource Use

- The application shall avoid unnecessary computational overhead.
- Model and hyperparameter options shall be configurable and computationally manageable.
- Raw dataset previews and large output tables shall be limited in size.
- Parallelism shall be used only when it is appropriately supported and does not create excessive resource use.
- Default model sets and search grids shall be suitable for an educational or intermediate-scale workload.

### 8.6 Type and Schema Compatibility

- The application shall handle different numerical and categorical data types.
- It shall maintain compatibility between training and prediction pipelines.
- It shall preserve feature names, feature order, target name, and problem type.
- Uploaded prediction data shall be validated before transformation.

### 8.7 Testing

- Individual modules shall be tested before integration.
- Tests shall use representative synthetic or fixture datasets.
- Tests shall cover:
  - CSV and XLSX loading.
  - Invalid or empty data.
  - Duplicate column handling.
  - Missing numeric and categorical values.
  - Duplicate-row detection.
  - Numerical/categorical column identification.
  - Classification and regression detection.
  - Preprocessing fit behavior.
  - Classification and regression model training.
  - Metric calculations.
  - Prediction schema validation.
  - Complete pipeline export and reload.

### 8.8 Documentation

- The repository shall include setup instructions.
- The README shall explain installation and execution.
- Public module responsibilities shall be documented.
- Dataset expectations and prediction schema behavior shall be documented.
- Known limitations shall be stated clearly.

## 9. Complete Development Roadmap

Development shall proceed one phase at a time. Before implementation begins, the architecture and module responsibilities shall be explained. Each implementation phase shall be followed by focused testing before proceeding.

| Phase | Scope |
|---|---|
| 1 | Project setup and data ingestion |
| 2 | Automated data profiling |
| 3 | Automated data cleaning |
| 4 | Dynamic preprocessing pipeline |
| 5 | Classification and regression detection |
| 6 | Dynamic model selection |
| 7 | Model training |
| 8 | Model evaluation and comparison |
| 9 | Hyperparameter optimization |
| 10 | Prediction on unseen datasets |
| 11 | Model export and download |
| 12 | Streamlit integration and UI development |
| 13 | Testing, debugging, and validation |
| 14 | Documentation, GitHub repository preparation, and deployment |

## 10. Development and Delivery Instructions

- Build the project phase by phase.
- Do not generate the entire application in one implementation step.
- Before implementation, explain the architecture and responsibilities of each module.
- Implement only the requested phase.
- Test each module independently.
- Reuse existing code instead of duplicating functionality.
- Avoid unnecessary dependencies and features.
- Do not introduce advanced features outside the agreed scope without approval.
- Keep implementation suitable for an intermediate-level Python and machine-learning developer.
- Resolve one clear phase objective before beginning the next phase.
- Document any behavior that differs from the requirements.

## 11. Acceptance Criteria

The project shall be considered complete when all of the following are true:

- A user can upload a valid CSV or XLSX dataset.
- The application validates empty, malformed, and unsupported inputs.
- Duplicate column names are handled safely.
- Dataset dimensions and previews are visible.
- Profiling reports types, missing values, duplicates, and summary statistics.
- Cleaning creates a separate cleaned copy and reports changes.
- Numerical and categorical preprocessing is dynamically selected from the dataset.
- A complete pipeline prevents data leakage and handles unseen categories.
- The problem type can be automatically suggested and manually corrected.
- Suitable classification or regression models are trained dynamically.
- Evaluation results and model comparison charts are displayed.
- The best model is selected using a task-appropriate metric rather than accuracy alone.
- Optional hyperparameter optimization is available and does not run unless requested.
- Unseen CSV/XLSX data can be uploaded and validated.
- Prediction results can be downloaded.
- The complete fitted pipeline can be downloaded through Joblib.
- Reloaded exported pipelines contain or expose enough schema information for prediction validation.
- Individual modules have passing focused tests.
- The Streamlit application runs successfully and is documented for setup and use.

## 12. Explicitly Out of Scope

Unless separately approved, the project shall not introduce:

- Real-time or streaming training.
- Deep-learning frameworks.
- Data-storage or database platforms.
- Authentication or multi-user account management.
- Cloud-specific deployment features.
- Fixed or hardcoded dataset handling.
- Advanced automated feature engineering beyond the agreed preprocessing scope.
- Complex experiment-tracking or model registry platforms.
- Production orchestration or distributed training.
- Image, text, audio, or time-series modeling as primary workflows.
