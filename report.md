# Report: Predicting Employee Attrition (max 4 pages)

_Write this in your own words. Suggested sections:_

1. **Problem & data** -We wanted to predict whether an employee will leave a company, because turnover is costly and disrupts teams. We used the IBM HR Analytics Employee Attrition dataset from Kaggle, which has 1,470 employees and 35 columns. About 16% of employees left, so the data is imbalanced.
   
2. **Approach** - Before modeling, we dropped columns that couldn't help predict anything, like the employee ID and columns with the same value for everyone. We kept 80% of the employees for training and set aside 20% for testing. Numeric columns were scaled, and text columns were converted into numbers with one-hot encoding. We then trained two models, Logistic Regression and Random Forest, and tuned their settings using 5-fold cross-validation. Because far fewer employees left than stayed, we gave the models balanced class weights. We also fixed the random seeds so anyone can rerun our code and get the same results.
   
3.. **Results** 
| Model | Best settings | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | C = 0.1 | 0.831 | 0.812 | 0.381 | 0.681 | 0.489 |
| Random Forest | 500 trees, no max depth, min leaf = 1 | 0.809 | 0.792 | 0.485 | 0.340 | 0.400 |

Full table: `results/model_metrics.csv`

![ROC curves](results/roc_curves.png)
![Confusion matrices](results/confusion_matrices.png)

Logistic Regression had the better AUC and found 68% of the employees who left. Random Forest was more precise but missed most leavers. The cross-validation and test scores are close, so the models are not badly overfit.

4. **What worked / what did not** - e.g., class imbalance, recall vs. precision trade-off, Random Forest not beating Logistic Regression.

5. **Strongest predictors**

![Top predictors](results/top_predictors.png)

OverTime was by far the strongest predictor, followed by JobSatisfaction, StockOptionLevel, MaritalStatus, and EnvironmentSatisfaction.
   
6. **What I learned about working with an AI coding agent.**
We switched from ChatGPT, which was in our proposal, to Claude. Claude wrote the exploration and modeling code, the requirements file, and the templates, and walked us through creating and uploading the GitHub repo. It was useful for getting a complete, reproducible project structure quickly. We still had to check its work ourselves: we confirmed the dataset file was the original CSV, uploaded and verified the files, edited the README and AI log with our own information, and made sure we understood what each script does. We learned that an AI agent saves a lot of time, but we are responsible for understanding the code and checking the results.
