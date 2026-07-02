# Road Accident Collision Prediction — Male Drivers Aged 30–39

An end-to-end R analysis that identifies which environmental and behavioural factors influence collision likelihood among male drivers aged 30–39, and builds machine learning models to predict that likelihood.

---

## Project Overview

Using Victorian road accident data, this project:
1. Explores accident patterns across age groups and sexes using SQL queries (`sqldf`)
2. Focuses on the highest-risk group — **male drivers aged 30–39**
3. Tests statistical associations between collision likelihood and four key predictors (Chi-square tests)
4. Trains and evaluates three classifiers: **Logistic Regression**, **Random Forest**, and **XGBoost**
5. Handles class imbalance with **SMOTE** oversampling

---

## Input Data

Five CSV files are loaded interactively via `file.choose()`:

| File | Description |
|---|---|
| `person.csv` | Driver/passenger demographics (age group, sex, road user type, helmet/belt worn) |
| `accident_event.csv` | Event type per accident (e.g., Collision, Other) |
| `atmosphere_condition.csv` | Weather/atmospheric conditions at time of accident |
| `urban_rural.csv` | Degree of urbanisation of the accident location |
| `road_condition.csv` | Road surface condition |

---

## Outputs

| File | Description |
|---|---|
| `male_driver_3039.csv` | Filtered and joined dataset for male drivers aged 30–39 |
| `final_predictions.csv` | Test-set predictions from all three models with probabilities |

---

## Analysis Pipeline

### 1. Exploratory Data Analysis
- Counts accidents by age group to identify the highest-risk group
- Breaks down collisions by sex within the 30–39 age group
- Profiles the most common accident event type for male drivers 30–39

### 2. Feature Selection — Chi-Square Tests
Four categorical predictors are tested for independence against `collision_likelihood`:

| Predictor | Variable |
|---|---|
| Helmet / seatbelt worn | `HELMET_BELT_WORN` |
| Atmospheric condition | `ATMOSPH_COND_DESC` |
| Urban / rural area | `DEG_URBAN_NAME` |
| Road surface condition | `SURFACE_COND_DESC` |

All four returned **p-value < 0.05**, confirming significant associations and their inclusion as model features.

### 3. Machine Learning Pipeline

| Step | Detail |
|---|---|
| Encoding | One-hot encoding via `model.matrix()` |
| Train/test split | 70/30, `set.seed(123)` |
| Class imbalance | SMOTE (`smotefamily`, K=5) |
| Threshold tuning | Max-F1 grid search over [0.2, 0.8] |

#### Models Trained

| Model | Notes |
|---|---|
| Logistic Regression | Baseline + SMOTE variant |
| Random Forest | 200–300 trees, importance plots |
| XGBoost | 300 rounds, `scale_pos_weight` for imbalance |

#### Evaluation Metrics
Accuracy, Precision, Recall, Specificity, F1, AUC — reported for all five model variants in a single comparison table.

---

## Requirements

```r
install.packages(c(
  "sqldf",
  "dplyr",
  "readr",
  "caret",
  "pROC",
  "randomForest",
  "smotefamily",
  "xgboost"
))
```

---

## How to Run

1. Open `D_HD.R` in RStudio
2. Run the script — `file.choose()` dialogs will prompt you to select the five input CSVs in order:
   - `person.csv`
   - `accident_event.csv`
   - `atmosphere_condition.csv`
   - `urban_rural.csv`
   - `road_condition.csv`
3. The script will produce:
   - `male_driver_3039.csv` in the working directory
   - `final_predictions.csv` in the working directory
   - ROC curve plots and variable importance charts

---

## Key Findings

- Drivers aged **30–39** are the most frequently involved age group in accidents
- Among this group, **males** significantly outnumber females in accident records
- **Collision** is the dominant accident event type for male 30–39 drivers
- All four environmental/behavioural features showed statistically significant associations with collision likelihood (χ² test, p < 0.05)
