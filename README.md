# 🏠 House Price Prediction (Ames Housing)

This project builds a complete machine learning pipeline to predict residential property prices using the Ames Housing dataset. It demonstrates end-to-end workflow design, including data preprocessing, feature engineering, model optimization, and evaluation.

---

## 📊 Problem Overview

* **Type:** Supervised Regression
* **Goal:** Predict house sale prices based on structured property features
* **Dataset:** Ames Housing (1,460 samples, 80+ features)
* **Challenge:** Mixed data types, missing values, skewed target, high dimensionality

---

## 🔍 Exploratory Data Analysis

Key insights from EDA:

* Sale prices are **right-skewed**, requiring log transformation
* Strong correlations with:

  * `OverallQual`
  * `GrLivArea`
  * `TotalSF` (engineered feature)
* Significant **missing data** in multiple categorical features
* Presence of **non-linear relationships**

---

## 🛠️ Feature Engineering

Custom features were added to improve model performance:

* **TotalSF** = Total basement + 1st floor + 2nd floor area
* **HouseAge** = Year sold − Year built
* **Log transformation** applied to target (`SalePrice`)

---

## ⚙️ Data Preprocessing Pipeline

Implemented using `scikit-learn` pipelines:

### Numerical Features

* Missing value imputation (median)
* Power transformation (Yeo-Johnson)

### Categorical Features

* Missing value imputation (most frequent)
* One-hot encoding with unknown category handling

---

## 🤖 Models

### Baseline Model

* Linear Regression (for comparison)

### Final Model

* LightGBM Regressor inside a pipeline

---

## 🔧 Hyperparameter Tuning

Used **RandomizedSearchCV** for efficient optimization:

* 30 random combinations
* 3-fold cross-validation
* Parallel processing (`n_jobs=-1`)

### Tuned Parameters

* `n_estimators`
* `learning_rate`
* `max_depth`
* `num_leaves`
* `min_child_samples`
* `subsample`
* `colsample_bytree`

---

## 📈 Evaluation Metrics

Performance evaluated on the **original price scale (USD)**:

* **RMSE:** $29,822
* **MAE:** $16,270
* **R² Score:** 0.884

---

## 📉 Model Diagnostics

* **Actual vs Predicted Plot:** strong alignment along diagonal
* **Residual Plot:** mostly centered around zero with mild spread
* Indicates good generalization with limited systematic error

---

## 🧰 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* LightGBM
* Matplotlib, Seaborn

---

## 🚀 Key Takeaways

* Pipeline-based design prevents data leakage
* Feature engineering significantly improves performance
* RandomizedSearchCV provides efficient hyperparameter tuning
* Gradient boosting models outperform linear baselines on structured data

---

## 📌 Future Improvements

* Add **early stopping** for faster training
* Apply **feature selection / importance analysis (SHAP)**
* Experiment with **XGBoost / CatBoost / stacking ensembles**
* Handle outliers more explicitly

---

## 📎 Conclusion

This project demonstrates strong practical understanding of:

* end-to-end ML pipelines
* preprocessing mixed data
* model tuning strategies
* regression evaluation in real-world units

---
