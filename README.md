# Can AI Predict When an Employee Will Quit?

FIN410 Data Mining & Machine Learning, Project 2

**Team:** Kendrick Moreira (Kjm73@njit.edu) Valeria Gonzalez (Vg485@njit.edu)

## Problem
Predict whether an employee will leave (Attrition = Yes) from HR data, and identify the strongest predictors.

## Dataset
- IBM HR Analytics Employee Attrition & Performance (synthetic, created by IBM data scientists)
- Source: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
- Size: 1,470 rows, 35 columns, 16.1% attrition
- License: check the Kaggle page. The file (228 KB) is included in `data/`; if it cannot be redistributed, delete it and download from the link above into `data/`.

## Approach
- Drop constant columns (`EmployeeCount`, `Over18`, `StandardHours`) and the ID (`EmployeeNumber`)
- Stratified 80/20 train/test split, seed 42
- Scale numeric and one-hot encode categorical features (fit on training data only)
- Models: Logistic Regression and Random Forest, both with balanced class weights
- Tuning: 5-fold stratified CV grid search on ROC-AUC
- Metrics: ROC-AUC, precision, recall, F1, confusion matrix; permutation importance for predictors

## Results (test set)
| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.812 | 0.381 | 0.681 | 0.489 |
| Random Forest | 0.792 | 0.485 | 0.340 | 0.400 |

Top predictor: OverTime, followed by JobSatisfaction, StockOptionLevel, MaritalStatus, EnvironmentSatisfaction. Full tables and figures can be found in `results/`.

## How to reproduce
Python 3.12.3 (tested).
```bash
git clone https://github.com/TheKDJ/employee-attrition-prediction.git
cd employee-attrition-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                # about 1 minute
python run_all.py --quick        # smaller grids, a few seconds
```
No API keys are needed. All paths are relative and all random seeds are fixed (42).

## Repo contents
- `run_all.py`: single entry point
- `src/01_explore.py`, `src/02_train_evaluate.py`, `src/config.py`
- `data/`: dataset
- `results/`: metrics tables and figures
- `ai_log/`: prompts given to the AI agent and notes
- `report.md`: write-up (max 4 pages)
- `slides/`: presentation
