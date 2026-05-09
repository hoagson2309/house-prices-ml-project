# House Price Prediction — Ames Housing Dataset

A complete end-to-end machine learning pipeline for predicting residential property sale
prices. Built on the Ames Housing dataset, this project covers data cleaning, feature
engineering, model tuning, ensemble learning, and evaluation.

---

## Problem Overview

| | |
|---|---|
| **Type** | Supervised Regression |
| **Goal** | Predict house sale prices from structured property features |
| **Dataset** | Ames Housing -- 1,460 samples, 80+ features |
| **Target** | `SalePrice` (log-transformed during training) |
| **Challenge** | Mixed data types, missing values, skewed target, high dimensionality |

---

## Project Structure

```
├── train.csv                      # Ames Housing dataset
├── house_price_prediction.py      # Full pipeline (main script)
└── README.md
```

---

## Exploratory Data Analysis

Key findings from EDA:

- `SalePrice` is **right-skewed** → log transformation applied to stabilize variance
- Strongest correlations with `SalePrice`: `OverallQual`, `GrLivArea`, `TotalSF`
- Multiple features have **significant missing data** requiring careful imputation
- Several **non-linear relationships** present → tree-based models preferred over linear

---

## Feature Engineering

Custom features engineered to improve predictive signal:

| Feature | Formula | Meaning |
|---|---|---|
| `TotalSF` | `TotalBsmtSF + 1stFlrSF + 2ndFlrSF` | Total interior square footage |
| `HouseAge` | `YrSold − YearBuilt` | Age of house at time of sale |
| `RemodAge` | `YrSold − YearRemodAdd` | Years since last remodel |
| `IsNew` | `YearBuilt == YrSold` | Whether house was brand new at sale |
| `TotalBaths` | `FullBath + 0.5×HalfBath + BsmtFullBath + 0.5×BsmtHalfBath` | Weighted bathroom count |
| `TotalPorch` | Sum of all porch area features | Total outdoor living space |

> Original component columns (`TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`) were dropped after
> creating `TotalSF` to avoid multicollinearity.

---

## Preprocessing Pipeline

Built with `scikit-learn` `ColumnTransformer` and `Pipeline` to prevent data leakage:

### Numerical Features
- Median imputation for missing values
- Yeo-Johnson power transformation (handles skewness + standardizes)

### Categorical Features
- Most-frequent imputation for missing values
- One-hot encoding with `handle_unknown="ignore"` for unseen categories

---

## Models

### 1. Baseline — Linear Regression
A simple linear model used as a performance reference point. Any advanced model
should meaningfully outperform this.

### 2. LightGBM (Tuned)
A gradient boosting model tuned via `RandomizedSearchCV`:

- **20 random combinations** sampled from `param_dist`
- **3-fold cross-validation** per combination
- **60 total fits** — fast but effective
- Tuned parameters: `n_estimators`, `learning_rate`, `max_depth`, `num_leaves`,
  `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`

### 3. Stacking Ensemble — LightGBM + XGBoost → Ridge *(Best Model)*

Two complementary gradient boosting models are combined via a Ridge meta-learner:

```
Layer 1 (Base Learners)              Layer 2 (Meta-Learner)
┌──────────────────────┐
│  LightGBM (tuned)    │──┐
└──────────────────────┘  ├──→  Ridge Regression  ──→  Final Prediction
┌──────────────────────┐  │
│  XGBoost             │──┘
└──────────────────────┘
```

- `cv=5` inside `StackingRegressor` generates out-of-fold predictions to train Ridge,
  preventing data leakage between layers
- LightGBM and XGBoost use different tree-growth strategies, making their errors
  complementary and improving ensemble diversity

---

## Results

All metrics evaluated on the **original dollar scale** after reversing the log transform:

| Model | Train RMSE | Test RMSE | MAE | R² |
|---|---|---|---|---|
| Linear Regression | — | $26,633 | $15,175 | 0.8716 |
| LightGBM (Tuned) | $17,115 | $21,453 | $14,648 | 0.9167 |
| **Stacking Ensemble** | — | **$19,910** | **$14,197** | **0.9282** |

---

## Model Diagnostics

**Actual vs Predicted Plot**
- Points align closely along the diagonal across all price ranges
- Slight underestimation at the very low end ($50k–$80k) — expected due to
  fewer training samples in that range

**Residual Plot**
- Residuals mostly within **±$50,000** (down from ±$300,000 in the baseline)
- Centered around zero with no strong systematic bias
- Mild heteroscedasticity at higher prices — typical for housing data

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Preprocessing | `scikit-learn` |
| Models | `lightgbm`, `xgboost`, `scikit-learn` |
| Tuning | `RandomizedSearchCV` |

---

## Key Takeaways

- **Pipeline-based design** prevents data leakage between preprocessing and modelling
- **Outlier removal** significantly reduced maximum residuals ($300k → $110k)
- **Feature engineering** captures domain knowledge (age, size, bathrooms) not explicit in raw data
- **Regularization tuning** (`reg_alpha`, `reg_lambda`, `min_child_samples`) directly
  reduced the train/test RMSE gap from 3× down to near 1×
- **Stacking** outperforms any single model by leveraging complementary learners

---

## Future Improvements

- Apply **SHAP values** for feature importance and model interpretability
- Add **early stopping** with a validation set to speed up LightGBM training
- Experiment with **CatBoost** as a third base learner in the stack
- More aggressive **outlier detection** using IQR or isolation forest
- Submit to Kaggle leaderboard using `test.csv`

---

## Conclusion

This project demonstrates a production-style ML workflow:
end-to-end pipeline design, principled feature engineering, efficient hyperparameter
search, overfitting mitigation, and ensemble modelling — all evaluated in interpretable,
real-world units (USD).