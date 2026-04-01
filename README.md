# Credit Card Fraud Detection

Machine learning project for detecting fraudulent credit card transactions using the Kaggle-style anonymized dataset.

## Project Overview

This project uses a Jupyter notebook pipeline to:
- load and inspect transaction data
- preprocess and clean the dataset
- handle class imbalance using SMOTE
- train multiple classification models
- compare model performance using precision, recall, F1-score, and ROC-AUC
- visualize performance and feature importance

## Project Structure

```text
Algonive_Credit_Card_Fraud_Detection/
|-- app.ipynb
|-- README.md
|-- Data/
|   |-- creditcard.csv
|-- Data.zip
|-- .venv/
|-- requirements.txt
```

## Models Used

- Logistic Regression
- Random Forest
- Gradient Boosting
- Support Vector Machine (RBF kernel)

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- imbalanced-learn (SMOTE)
- matplotlib, seaborn
- tqdm (progress bars)
- Jupyter Notebook

## Setup Instructions

### 1. Create and activate virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Ensure dataset is present

Required file:
- `Data/creditcard.csv`

If not present, extract it from `Data.zip`.

### 4. Run the notebook

```powershell
jupyter notebook app.ipynb
```

Then run cells from top to bottom.

## Notebook Pipeline

1. Import libraries
2. Load dataset and explore class distribution
3. Preprocess data (remove duplicates, split features/target)
4. Train/test split with stratification
5. Feature scaling
6. SMOTE oversampling
7. Train models (with progress bars)
8. Evaluate and compare models
9. Plot metrics, ROC curves, confusion matrices
10. Analyze feature importance
11. Print final summary and recommendations

## Runtime Notes

- Total runtime depends heavily on CPU and memory.
- The SVM (RBF) step is usually the slowest step.
- Typical CPU runtime can range from tens of minutes to hours depending on hardware.

## Improvement Ideas

- Replace RBF SVM with a faster model for large data.
- Try GPU-capable libraries (for example, XGBoost/LightGBM with GPU support).
- Add hyperparameter tuning and model persistence.
- Add a reproducible `requirements.txt` and/or `environment.yml`.