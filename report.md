# Report: Predicting Employee Attrition

1. **Problem & data** - The goal of our project was to predict whether an employee is likely to leave a company, since employee turnover can be costly and negatively affect team productivity. We used the IBM HR Analytics Employee Attrition dataset from Kaggle, which contains 1,470 employee records and 35 columns. Only about 16% of employees in the dataset left the company, making the data imbalanced because the majority of employees stayed.
   
2. **Approach** - Before training our models, we cleaned and prepared the dataset by removing columns that did not provide useful information for predicting employee attrition, such as employee IDs and columns with constant values. We then split the dataset into 80% for training and 20% for testing. Numerical variables were scaled, while categorical variables were converted into a numerical format using one-hot encoding so the models could process them. We trained two machine-learning models, Logistic Regression and Random Forest, and used 5-fold cross-validation to find the best hyperparameter settings. Since the dataset was imbalanced, we applied balanced class weights to give more importance to employees who left the company. Lastly, we set fixed random seeds to ensure our results were consistent and reproducible whenever the code was run again.
   
3. **Results** 
| Model | Best settings | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | C = 0.1 | 0.831 | 0.812 | 0.381 | 0.681 | 0.489 |
| Random Forest | 500 trees, no max depth, min leaf = 1 | 0.809 | 0.792 | 0.485 | 0.340 | 0.400 |

Logistic Regression correctly flagged 32 of the 47 employees who left but also raised 52 false alarms, while Random Forest caught only 16 with 17 false alarms.

Full table: `results/model_metrics.csv`

![ROC curves](results/roc_curves.png)
![Confusion matrices](results/confusion_matrices.png)

Logistic Regression had the better AUC and found 68% of the employees who left. Random Forest was more precise but missed most leavers. The cross-validation and test scores are close, so the models are not badly overfit.

4. **What worked / what did not** -
   
Logistic Regression worked better than Random Forest. It had a higher AUC (0.81 vs 0.79) and caught 68% of the employees who left, while Random Forest caught only 34%. The simpler model may have done better because the dataset is small (1,470 employees) and the Random Forest may have overfit.

The main difficulty was class imbalance: only about 16% of employees left. We used balanced class weights, which helped recall, but precision stayed low (38% for Logistic Regression), so many employees flagged as likely to leave actually stayed. This means the model is better as a warning tool for HR to review than as a final decision. We also used a synthetic dataset, so the results may not match a real company.

5. **Strongest predictors**

![Top predictors](results/top_predictors.png)

OverTime was by far the strongest predictor, followed by JobSatisfaction, StockOptionLevel, MaritalStatus, and EnvironmentSatisfaction.
   
6. **What I learned about working with an AI coding agent.**
We switched from ChatGPT, which was in our proposal, to Claude. Claude wrote the exploration and modeling code, the requirements file, and the templates, and walked us through creating and uploading the GitHub repo. It was useful for getting a complete, reproducible project structure quickly. We still had to check its work ourselves: we confirmed the dataset file was the original CSV, uploaded and verified the files, edited the README and AI log with our own information, and made sure we understood what each script does. We learned that an AI agent saves a lot of time, but we are responsible for understanding the code and checking the results.
