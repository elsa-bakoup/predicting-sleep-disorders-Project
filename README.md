# Predicting Sleep Disorders with Machine Learning
 
Can demographic, lifestyle and physiological data flag adults who may have a sleep disorder? This project compares four supervised classification models (Logistic Regression, Decision Tree, Random Forest and K-Nearest Neighbors) on the same dataset, with the same preprocessing and the same evaluation setup, so the comparison is fair and reproducible.
 
**Best model: Random Forest.** It scored 0.960 accuracy, 0.935 macro F1 and 0.996 macro ROC-AUC on a held-out test set.
 
*Team project for DATA 221 (Introduction to Data Science), University of Calgary.*
 
---
 
## Dataset
 
[Sleep Health and Lifestyle Dataset](https://www.kaggle.com/) (Kaggle)
 
- **374 samples.** The data is synthetic and was created for illustrative purposes.
- **Features:** gender, age, occupation, sleep duration, quality of sleep, physical activity level, stress level, BMI category, blood pressure, daily steps and heart rate.
- **Target:** `Sleep Disorder`, with three classes: **None**, **Insomnia** or **Sleep Apnea**.
- **Class balance:** moderately imbalanced. 59% of samples have no sleep disorder.
 
## Approach
 
### 1. Data splitting and leakage prevention
- Stratified 80/20 train-test split with a fixed random seed, so class proportions are preserved and results are reproducible.
- The test set was used only once, for the final evaluation.
- All preprocessing was fitted on the training portion of each fold and then applied to the validation fold and the test set. This prevents data leakage.
 
### 2. Preprocessing pipeline (scikit-learn `Pipeline`)
- Dropped uninformative columns such as `Person ID`.
- Corrected data types and standardized inconsistent category labels.
- Imputed missing values: median for numeric features, most frequent value for categorical features.
- Scaled numeric features where needed.
- Inspected outliers and removed them where necessary.
 
### 3. Models
| Model | Why it was included |
|---|---|
| Logistic Regression | Linear, interpretable baseline |
| Decision Tree | Captures nonlinear, rule-based decisions |
| Random Forest | Ensemble of trees that generalizes better |
| KNN | Distance-based nonlinear classifier |
 
### 4. Hyperparameter tuning
`GridSearchCV` with `StratifiedKFold` cross-validation, run on the training set only. Parameters tuned include:
- `max_depth` and `min_samples_split` for Decision Tree and Random Forest, plus `n_estimators` for Random Forest
- regularization strength for Logistic Regression
- `n_neighbors` for KNN
 
### 5. Evaluation
Macro-averaged **precision, recall, F1-score and ROC-AUC**, plus confusion matrices. Because the classes are imbalanced, accuracy is reported but not relied on. **Recall** was treated as the most important metric, because a missed sleep disorder costs more than a false alarm in a screening context. Feature importance, permutation importance and logistic regression coefficients were also used to interpret the models.
 
## Results
 
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro) |
|---|---|---|---|---|---|
| Logistic Regression | 0.947 | 0.922 | 0.926 | 0.920 | 0.986 |
| Decision Tree | 0.947 | **0.946** | 0.913 | 0.925 | 0.994 |
| KNN | 0.933 | 0.900 | 0.918 | 0.906 | 0.994 |
| **Random Forest** | **0.960** | 0.937 | **0.935** | **0.935** | **0.996** |
 
![Model comparison](images/model_comparison.png)
 
### Key findings
- **Random Forest performed best on 4 of the 5 metrics,** including recall. Averaging many trees reduces overfitting, which helps on a small dataset.
- **Decision Tree came a close second** and had the highest precision. It is also the easiest model to interpret, but it is more likely to overfit.
- **Logistic Regression did reasonably well.** That suggests some linear relationships exist, but the gap with the tree-based models shows the patterns are not purely linear.
- **KNN performed worst.** It struggled with the class imbalance and is sensitive to feature scaling.
- **Insomnia was the hardest class to predict** for every model. All of Random Forest's errors involved Insomnia: 3 misclassifications out of 75 test samples.
 
![Per-class recall](images/per_class_recall.png)
 
![Random Forest confusion matrix](images/confusion_matrix_random_forest.png)
 
- **Most influential features for Random Forest:** BMI category (Overweight), systolic and diastolic blood pressure, age and sleep duration.
 
![Top 10 Random Forest features](images/feature_importance_random_forest.png)
 
## Limitations
- **Small dataset (374 rows):** it increases the risk of overfitting, especially for the Decision Tree.
- **Synthetic data:** it is cleaner than real patient data, so these scores probably overstate real-world performance.
- **One preprocessing pipeline for all models:** this keeps the comparison consistent, but it may not be optimal for every model.
- **Class imbalance:** it makes accuracy misleading on its own, which is why the macro-averaged metrics are emphasized.
 
## Future work
- Use a larger, real-world clinical dataset.
- Use nested cross-validation to get a less biased estimate of generalization.
- Try more advanced models, such as gradient boosting.
 
> **Disclaimer:** This is an educational project trained on synthetic data. It is not a medical or diagnostic tool.
 
## Tech stack
Python · pandas · NumPy · scikit-learn · Matplotlib
 
## How to run
```bash
git clone https://github.com/elsa-bakoup/predicting-sleep-disorders-Project.git
cd predicting-sleep-disorders-Project
pip install pandas numpy scikit-learn matplotlib
```
Then open the project notebook in Jupyter and run all cells. The dataset can be downloaded from Kaggle (*Sleep Health and Lifestyle Dataset*).
 
## Team
| Member | Main contribution |
|---|---|
| Duy Khanh Nguyen | Logistic Regression, preprocessing |
| Anne Tran | KNN, metrics comparison |
| **Elsa Bakoup** | **Decision Tree, results analysis, discussion** |
| Oghenetano Ojekudo | Random Forest |
 
All members contributed to hyperparameter tuning, cross-validation, model evaluation and overall project design.
 
