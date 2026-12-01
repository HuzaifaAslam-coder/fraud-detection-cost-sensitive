# Cost-Sensitive Credit Card Fraud Detection

Credit card fraud detection with XGBoost. Picks the decision threshold that minimises business cost.

## Business problem
A missed fraud costs money, and a false alarm costs customer goodwill and review time. The goal is to choose the model and decision threshold that minimise total cost, not just maximise accuracy.

## Data
ULB Credit Card Fraud Detection dataset (Kaggle): https://www.kaggle.com/mlg-ulb/creditcardfraud

284,807 transactions made by European cardholders over about two days, of which 492 are fraud (0.17%). Features V1 to V28 are anonymised (PCA), plus Time, Amount and Class. The data file is not stored in this repository. Download it from Kaggle and place it next to the notebooks.

## Approach
1. Exploratory analysis of class imbalance, amounts and time.
2. Baseline: logistic regression with balanced class weights.
3. Compared logistic regression, XGBoost with class weights and XGBoost with SMOTE using 3-fold cross-validation on the training data only (SMOTE applied inside the pipeline to avoid leakage).
4. Evaluated the chosen model once on an untouched, stratified 20% test set.
5. Metrics: precision-recall AUC, precision and recall (accuracy is misleading at a 0.17% fraud rate).

## Results

| Model | CV PR-AUC | CV precision (0.5) | CV recall (0.5) |
|---|---|---|---|
| Logistic regression (balanced) | 0.751 | 0.059 | 0.906 |
| XGBoost (class weight) | 0.848 | 0.873 | 0.817 |
| XGBoost + SMOTE | 0.844 | 0.666 | 0.838 |

On the untouched test set (98 fraud cases):

| Model | PR-AUC | Frauds caught | Frauds missed | False alarms |
|---|---|---|---|---|
| Logistic regression baseline | 0.718 | 90 | 8 | 1,447 |
| XGBoost (class weight) | 0.877 | 84 | 14 | 19 |

XGBoost trades 6 fewer caught frauds for about 76 times fewer false alarms, with precision 0.816 and recall 0.857 at the 0.5 threshold. SMOTE did not improve on class weights, so the simpler approach was kept.

![Precision-recall curves](pr_curves_compare.png)
![Cost curve](cost_curve.png)

## Key findings from the exploratory analysis
- Fraud is only 0.17% of transactions, so a model that always predicts "not fraud" would be about 99.8% accurate and catch nothing.
- The median fraud amount (9.25) is lower than the normal median (22.00), so amount alone cannot separate fraud.
- The fraud rate peaks around hour 2 of the data, but the data covers only about two days, so this should not be generalised.
- Choosing the threshold by cost (assuming a missed fraud costs 122 and a false alarm 5) cuts total cost by [P1]% versus the default 0.5 threshold.

## Project progress
- [x] 01 Exploratory analysis (`notebooks/01_eda.ipynb`)
- [x] 02 Baseline model (`notebooks/02_baseline_model.ipynb`)
- [x] 03 XGBoost and imbalance handling (`notebooks/03_xgboost_imbalance.ipynb`)
- [x] 04 Cost matrix and threshold selection
- [ ] 05 SHAP explanations

## Limitations
- The test set has only 98 fraud cases, so the metrics are noisy.
- Features V1 to V28 are anonymised, so they cannot be explained in business terms (SHAP will show which matter most).
- The data covers two days of transactions from European cardholders and may not generalise to other periods or markets.

## Tools
Python, pandas, scikit-learn, XGBoost, imbalanced-learn, matplotlib, seaborn
