# Report: Predicting Employee Attrition

1. **Problem & Data** - The goal of our project was to predict whether an employee is likely to leave a company, since employee turnover can be costly and negatively affect team productivity. We used the IBM HR Analytics Employee Attrition dataset from Kaggle, which contains 1,470 employee records and 35 columns. Only about 16% of employees in the dataset left the company, making the data imbalanced because the majority of employees stayed.
   
2. **Approach** - Before training our models, we cleaned and prepared the dataset by removing columns that did not provide useful information for predicting employee attrition, such as employee IDs and columns with constant values. We then split the dataset into 80% for training and 20% for testing. Numerical variables were scaled, while categorical variables were converted into a numerical format using one-hot encoding so the models could process them. We trained two machine-learning models, Logistic Regression and Random Forest, and used 5-fold cross-validation to find the best hyperparameter settings. Since the dataset was imbalanced, we applied balanced class weights to give more importance to employees who left the company. Lastly, we set fixed random seeds to ensure our results were consistent and reproducible whenever the code was run again.
   
3. **Results** - 
| Model | Best settings | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | C = 0.1 | 0.831 | 0.812 | 0.381 | 0.681 | 0.489 |
| Random Forest | 500 trees, no max depth, min leaf = 1 | 0.809 | 0.792 | 0.485 | 0.340 | 0.400 |

Logistic Regression correctly flagged 32 of the 47 employees who left but also raised 52 false alarms, while Random Forest caught only 16 with 17 false alarms.

Full table: `results/model_metrics.csv`

![ROC curves](results/roc_curves.png)
![Confusion matrices](results/confusion_matrices.png)

Logistic Regression had the better AUC and found 68% of the employees who left. Random Forest was more precise but missed most leavers. The cross-validation and test scores are close, so the models are not badly overfit.

4. **What Worked / What Did Not** -
   
Logistic Regression performed better than Random Forest, achieving a higher AUC score of 0.81 compared to 0.79. It also correctly identified 68% of the employees who left the company, while Random Forest identified only 34%. One possible reason why Logistic Regression performed better is the relatively small dataset of 1,470 employees. Random Forest is a more complex model and may have overfit the training data, making it less effective when predicting unseen data.

One of the main challenges we faced was class imbalance, since only about 16% of employees left the company. Although using balanced class weights helped improve recall, Logistic Regression still had a relatively low precision of 38%. This means that many employees who were predicted to leave actually stayed with the company. Because of this limitation, the model would be more useful as an early warning tool for HR departments rather than a tool for making final decisions about employees. Another limitation is that we used a synthetic dataset, meaning our findings may not fully reflect employee behavior in real-world companies.

5. **Strongest Predictors** - 

![Top predictors](results/top_predictors.png)

OverTime was by far the strongest predictor, followed by JobSatisfaction, StockOptionLevel, MaritalStatus, and EnvironmentSatisfaction.
   
6. **What We Learned About Working With An AI Coding Agent** -

Although we originally planned to use ChatGPT in our proposal, we decided to switch to Claude during the development of our project. Claude helped us generate the code for data exploration and modeling, create the requirements file and project templates, and guided us through setting up and uploading our GitHub repository. Using an AI coding agent made the process more efficient and helped us build an organized and reproducible project. However, we still had to review and verify its work ourselves. This included confirming that we were using the original CSV dataset, uploading and checking the files, editing the README and AI-agent log with our own information, and making sure we understood the purpose of each script.

One of the most valuable things we learned from this experience is that AI can save a significant amount of time, but it should not replace our own understanding or critical thinking. Even though Claude helped generate the code, it was still our responsibility to understand how the models worked, verify the results, and make sure the project met all the requirements. This project and experience showed us how AI can be a useful tool in data mining and machine learning when combined with human judgment and oversight.
