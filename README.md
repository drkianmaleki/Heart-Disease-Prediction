# Heart Disease Prediction: End-to-End MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue)
![DVC](https://img.shields.io/badge/DVC-Data%20Versioning-purple)
![pytest](https://img.shields.io/badge/tests-pytest-green)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-black)
![Evidently](https://img.shields.io/badge/Monitoring-Evidently-teal)
![License](https://img.shields.io/badge/Use-Portfolio%20Project-lightgrey)

End-to-end MLOps pipeline for heart disease prediction, focused on reproducibility, experiment tracking, automated testing, CI/CD, and data drift monitoring.

> **Disclaimer:** This project is for educational and portfolio purposes only. It is not intended for clinical use, diagnosis, treatment decisions, or medical advice.

## Project overview

This project implements a machine learning pipeline for predicting the presence of heart disease using tabular clinical-style features. The goal is not only to train a classifier, but to demonstrate the supporting infrastructure required for a responsible machine learning lifecycle.

The project includes:

* **Data versioning** with DVC
* **Experiment tracking** with MLflow
* **Model training and evaluation** using scikit-learn
* **Automated testing** with pytest
* **CI/CD automation** with GitHub Actions
* **Data drift monitoring** with Evidently
* **Configuration-driven workflow** using `configs/config.yaml`

## Why this project matters

Many ML projects stop at model training. This repository focuses on what happens around the model:

* keeping data and code versioned
* tracking model experiments
* validating data and model behavior with tests
* automating checks through CI/CD
* monitoring drift after deployment-like data changes
* making the project reproducible and maintainable

This makes the project relevant for **Data Scientist**, **ML Engineer**, and **MLOps** roles.

## Dataset

The project uses a heart disease prediction dataset derived from the UCI Heart Disease dataset.

* **Task:** binary classification
* **Target:** presence or absence of heart disease
* **Features:** clinical-style variables such as age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, ECG results, maximum heart rate, exercise-induced angina, oldpeak, slope, vessels, and thalassemia category

Typical feature examples include:

| Feature    | Meaning                            |
| ---------- | ---------------------------------- |
| `age`      | Patient age                        |
| `sex`      | Biological sex encoded numerically |
| `cp`       | Chest pain type                    |
| `trestbps` | Resting blood pressure             |
| `chol`     | Serum cholesterol                  |
| `thalach`  | Maximum heart rate achieved        |
| `oldpeak`  | ST depression induced by exercise  |
| `target`   | Heart disease label                |

## Repository structure

```text
Heart-Disease-Prediction/
├── .github/
│   └── workflows/
│       └── pipeline.yml          # GitHub Actions CI/CD workflow
├── configs/
│   └── config.yaml               # Paths, model settings, and thresholds
├── data/
│   └── heart.csv.dvc             # DVC pointer file for dataset tracking
├── reports/                      # Generated drift reports, usually not committed
├── src/
│   ├── preprocess.py             # Data cleaning and preprocessing logic
│   ├── train.py                  # Model training and MLflow logging
│   ├── evaluate.py               # Evaluation utilities and metrics
│   ├── compare_runs.py           # MLflow run comparison
│   └── monitor_drift.py          # Evidently-based drift monitoring
├── tests/
│   ├── test_preprocess.py        # Preprocessing tests
│   ├── test_data.py              # Data validation tests
│   └── test_model.py             # Model behavior/performance tests
├── requirements.txt              # Python dependencies
├── .gitignore                    # Ignored local artifacts, data, and caches
└── README.md
```

## MLOps workflow

```text
Raw data
   │
   ▼
DVC data versioning
   │
   ▼
Preprocessing
   │
   ▼
Model training
   │
   ├── MLflow logs parameters
   ├── MLflow logs metrics
   └── MLflow logs model artifacts
   │
   ▼
Evaluation and model validation
   │
   ▼
pytest test suite
   │
   ▼
GitHub Actions CI/CD
   │
   ▼
Drift monitoring with Evidently
```

## Installation

Clone the repository:

```bash
git clone https://github.com/drkianmaleki/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows PowerShell:

```powershell
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data retrieval with DVC

The dataset is tracked with DVC. After installing dependencies, retrieve the data with:

```bash
dvc pull
```

If DVC remote storage is not configured on your machine, place the dataset manually in the expected data path defined in:

```text
configs/config.yaml
```

## Training

Run the training pipeline:

```bash
python src/train.py
```

The training script loads configuration values from:

```text
configs/config.yaml
```

During training, MLflow logs:

* model parameters
* evaluation metrics
* model artifacts
* run metadata

## Experiment tracking with MLflow

Start the MLflow UI:

```bash
mlflow ui
```

Then open the local MLflow dashboard in your browser, usually at:

```text
http://127.0.0.1:5000
```

Compare recorded runs programmatically:

```bash
python src/compare_runs.py
```

## Testing

Run the full test suite:

```bash
pytest tests/ -v
```

The tests cover:

* preprocessing behavior
* data validation
* expected model output behavior
* minimum model performance requirements

## Drift monitoring

Run drift monitoring:

```bash
python src/monitor_drift.py
```

The monitoring script compares reference data against simulated or incoming production-like data and generates an Evidently report.

In the current project analysis, **cholesterol (`chol`)** and **oldpeak** showed notable drift in the simulated production data.

### Why drift matters

For a heart disease prediction model, drift in clinically meaningful features can affect model reliability. For example:

* A shift in cholesterol distribution may indicate a different patient population or data collection process.
* A shift in oldpeak may affect the model because oldpeak is related to exercise-induced ST depression and cardiac stress.

When important predictive features drift, the model should be investigated and potentially retrained.

## CI/CD pipeline

The GitHub Actions workflow is located at:

```text
.github/workflows/pipeline.yml
```

The workflow is designed to:

1. install dependencies
2. run the pytest suite
3. train the model after tests pass
4. verify that performance meets minimum thresholds

This helps ensure that changes to code, data handling, or model logic do not silently break the pipeline.

## Model lifecycle summary

This project demonstrates a basic but complete MLOps lifecycle:

| Stage               | Tooling        |
| ------------------- | -------------- |
| Code versioning     | Git / GitHub   |
| Data versioning     | DVC            |
| Training            | scikit-learn   |
| Experiment tracking | MLflow         |
| Testing             | pytest         |
| CI/CD               | GitHub Actions |
| Drift monitoring    | Evidently      |

## Professional focus

This project is part of a professional machine-learning portfolio focused on:

* applied healthcare ML
* reproducible ML workflows
* MLOps fundamentals
* model validation
* experiment tracking
* post-training monitoring

## Future work

Potential improvements:

* add a small FastAPI or Streamlit interface
* add Docker support
* add model registry workflow with MLflow
* improve feature documentation
* add explainability with SHAP
* expand monitoring to include prediction drift and performance decay
* add scheduled CI runs for periodic pipeline validation

## Important note

This project should be interpreted as a machine-learning engineering and MLOps demonstration. It should not be used for clinical decision-making.
