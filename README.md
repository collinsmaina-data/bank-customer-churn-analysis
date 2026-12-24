# Bank Customer Churn Analysis & Classification

An end-to-end machine learning project that predicts which European bank customers are most likely to churn (`Exited`). The project takes a raw, messy multi-sheet Excel workbook through data cleaning, exploratory data analysis (EDA), feature engineering, Logistic Regression (with threshold tuning), and a cross-validated Random Forest classifier.

---

## Project Overview

- **Goal:** Build a classification model to identify bank customers at high risk of churning so retention teams can act early.
- **Dataset:** Account and demographic records for **10,000 customers** across **13 fields** (originally stored in two separate sheets inside `Bank_Churn_Messy.xlsx`).
- **Target Variable:** `Exited` (`1` = Churned, `0` = Retained).
- **Tech Stack:** Python, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.

---

## Step-by-Step Workflow

### 0. Data Cleaning & Merging (`Bank_Churn_Messy.xlsx` → `Bank_Churn_Cleaned.csv`)
Before modeling, the raw Excel workbook is cleaned and consolidated into a single analysis-ready CSV:
1. **Load & deduplicate:** Read the `Customer_Info` and `Account_Info` sheets and drop duplicate rows from each.
2. **Merge tables:** Perform a `one_to_one` inner merge on `CustomerId` (dropping the duplicate `Tenure` column from `Account_Info`).
3. **Standardize categories:** Replace inconsistent country labels (`"FRA"`, `"French"`) with `"France"`.
4. **Clean currency columns:** Strip the `€` symbol from `Balance` and `EstimatedSalary` and cast both to `float`.
5. **Encode binary flags:** Map `Yes`/`No` values in `HasCrCard` and `IsActiveMember` to `1`/`0`.
6. **Handle missing & invalid values:**
   - Fill missing `Surname` values with `"Unknown"`.
   - Impute missing `Age` values with the median age and cast to `int`.
   - Mask placeholder negative salaries (`-999999`) in `EstimatedSalary` and impute them with the median of valid salaries.
7. **Reorder & export:** Arrange all 13 columns in order and save to `Bank_Churn_Cleaned.csv`.

---

### 1. Objective 1 — Profile & Explore the Data
Loaded `Bank_Churn_Cleaned.csv` and ran a visual and statistical profile to understand feature distributions and churn drivers:
- Inspected structure, data types, and non-null counts (`churn.info()`).
- Calculated summary statistics (`min`, `max`, `mean`, quartiles) for numeric columns (`churn.describe()`).
- Built a **pairplot** (`sns.pairplot` with KDE diagonals, colored by `Exited`) to inspect pairwise feature relationships.
- Generated a **correlation heatmap** of numeric features (`coolwarm` scale from `-1` to `1`).
- Plotted **box plots** for every numeric feature grouped by `Exited`.
- Plotted **bar charts** showing churn rate (`Exited`) across all four categorical features: `Geography`, `Gender`, `HasCrCard`, and `IsActiveMember`.

---

### 2. Objective 2 — Prepare the Data for Modeling
Transformed the cleaned dataset into a model-ready feature matrix:
- **Feature selection:** Dropped non-predictive identifier columns (`CustomerId`, `Surname`).
- **Feature engineering:**
  - `balance_to_income` = `Balance / EstimatedSalary` (mean before splitting: **3.68**).
  - `income_v_products` = `EstimatedSalary / NumOfProducts`.
- **Visual checks:** Inspected engineered features against `Exited` using box plots (filtering `balance_to_income < 10` for readability).
- **Encoding:** One-hot encoded categorical text columns (`Geography`, `Gender`) using `pd.get_dummies(..., drop_first=True, dtype=int)` to avoid multicollinearity.
- **Train/Test Split:** Split the dataset into **80% training / 20% testing** (`test_size=0.2`, `random_state=42`).

---

### 3. Objective 3 — Logistic Regression & Threshold Tuning
Established a baseline linear classifier and evaluated both default and business-tuned thresholds:
- Fitted `LogisticRegression(solver="newton-cholesky")` on the training set.
- Evaluated performance using **confusion matrices**, **accuracy**, **precision**, **recall**, and **F1 score** on both training and test sets.
- Inspected feature coefficients (`lr.coef_[0]`) to understand each feature's directional impact on churn.
- Plotted the **ROC curve** against a random classifier baseline (**Test AUC: 0.79**).
- Plotted the **Precision & Recall curve** across probability thresholds on the training set.
- **Threshold optimization:** Selected the lowest probability threshold where **precision stays above 50%** (maximizing recall under that constraint) using `np.argmax(p_curve[:-1] > 0.5)`, then applied it to the unseen test set and reported the updated confusion matrix, precision, and recall.

---

### 4. Objective 4 — Random Forest & Hyperparameter Tuning
Built a non-linear ensemble model to compare against Logistic Regression:
1. **Default baseline:** Fitted `RandomForestClassifier(random_state=42)` and recorded test accuracy and ROC AUC.
2. **Hyperparameter tuning:** Used **`GridSearchCV`** with **5-fold cross-validation** (`scoring="roc_auc"`, `n_jobs=-1`) over:
   - `n_estimators`: `[100, 200]`
   - `max_depth`: `[None, 8, 12, 16]`
   - `min_samples_split`: `[2, 5, 10]`
   - `min_samples_leaf`: `[1, 2, 4]`
3. **Evaluation:** Reported best hyperparameters, final test accuracy, and final test ROC AUC for the tuned model.
4. **Feature importance:** Plotted a horizontal bar chart of `best_rf.feature_importances_` to highlight the strongest predictors of churn.

---

## Results Summary

| Model | Test Accuracy | Test ROC AUC | Notes |
| --- | :---: | :---: | --- |
| **Logistic Regression** | **0.823** | **0.79** | Default threshold (0.50): Precision `0.622`, Recall `0.247`, F1 `0.353` · Tuned threshold: `[best_threshold]` |
| **Random Forest (Default)** | **0.865** | **0.8556** | `random_state=42` |
| **Random Forest (Tuned)** | **0.8595** | **0.8686** | Best params: `max_depth=12`, `min_samples_leaf=4`, `min_samples_split=2`, `n_estimators=200` (5-fold `GridSearchCV`) |

## Repository Structure

```text
├── Bank Churn Analysis.ipynb       # Full end-to-end analysis & modeling notebook
├── Bank_Churn_Messy.xlsx           # Original two-sheet raw workbook
├── Bank_Churn_Cleaned.csv          # Cleaned, merged dataset (10,000 rows × 13 cols)
└── README.md

