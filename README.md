# ✈️ Flight Price Prediction Using Machine Learning

## Overview

This project presents an end-to-end machine learning solution for predicting flight ticket prices using structured tabular data. The focus is on **robust preprocessing, sound feature engineering, and proper pipeline design** to ensure strong generalization and production readiness, not just high accuracy.

The solution avoids common pitfalls such as data leakage, improper scaling, and ad‑hoc preprocessing, and follows best practices used in real-world ML systems.

---

## Problem Statement

Flight prices vary based on multiple interacting factors such as:

* Airline
* Source and destination
* Date of journey
* Departure and arrival times
* Flight duration
* Number of stops
* Additional flight information

The goal is to build a regression model capable of accurately predicting ticket prices while handling noisy, skewed, real-world data.

---

## Dataset

* Format: Excel (`.xlsx`)
* Type: Structured tabular data
* Size: ~10K records

### Key Columns

* `Airline`
* `Source`, `Destination`
* `Date_of_Journey`
* `Dep_Time`, `Arrival_Time`
* `Duration`
* `Total_Stops`
* `Additional_Info`
* `Price` (target)

---

## Exploratory Data Analysis (EDA)

Key observations from EDA:

* Presence of missing values in some categorical columns
* Duplicate records removed prior to modeling
* Strong right-skew in the target variable (`Price`)
* High variance in prices across airlines, duration, and number of stops

---

## Feature Engineering & Preprocessing

### Date & Time Processing

* Extracted day, month, and year from `Date_of_Journey`
* Extracted hour and minute from departure and arrival times

### Duration Handling

* Converted duration strings (e.g., `2h 50m`) to total minutes

### Categorical Features

* Encoded using `OneHotEncoder` with `handle_unknown='ignore'`

### Numerical Features

* Missing values handled using **median imputation**
* Standardization applied for model stability and pipeline reusability

All preprocessing steps are encapsulated inside an `sklearn` pipeline to prevent data leakage.

---

## Target Transformation

The target variable (`Price`) is highly skewed. To stabilize variance and improve learning:

```python
y = np.log1p(Price)
```

Predictions are converted back to the original scale using:

```python
price = np.expm1(prediction)
```

---

## Model Architecture

### Pipeline Structure

```
Numerical Features:
    SimpleImputer (median)
        ↓
    StandardScaler

Categorical Features:
    OneHotEncoder

↓
ColumnTransformer
↓
XGBoost Regressor
```

### Model Used

**XGBoost Regressor** with controlled complexity and regularization:

* `n_estimators = 500`
* `learning_rate = 0.05`
* `max_depth = 5`
* `min_child_weight = 3`
* Subsampling and L1/L2 regularization

---

## Model Performance

| Metric             | Train | Test      |
| ------------------ | ----- | --------- |
| R² Score           | ~0.96 | **~0.93** |
| MAE (actual price) | ~682  | **~812**  |

The model demonstrates:

* Strong generalization
* No severe overfitting
* Robust performance on noisy pricing data

---

## Model Persistence

The full pipeline (preprocessing + model) is saved using `joblib`:

```python
import joblib
joblib.dump(model, "flight_price_model.pkl")
```

Loading the model:

```python
model = joblib.load("flight_price_model.pkl")
```

---

## Making Predictions

```python
log_price_pred = model.predict(new_data)
price_pred = np.expm1(log_price_pred)
```

No manual preprocessing is required — the pipeline handles all transformations automatically.

---

## Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* XGBoost
* Matplotlib / Seaborn
* Joblib

---

## Conclusion

This project demonstrates a production-quality machine learning workflow, including:

* Thoughtful feature engineering
* Proper pipeline design
* Careful handling of skewed targets
* Balanced model complexity

It serves as a strong portfolio project and a solid foundation for deployment-oriented ML systems.

---

## Future Improvements

* SHAP-based model interpretability
* Detailed error analysis by flight category
* Feature selection and pruning
* REST API deployment (FastAPI)
* Model monitoring and retraining strategy

---

## Author

**Ahmed Essam**
Machine Learning Engineer
GitHub: [https://github.com/ahmedessammdev-hub](https://github.com/ahmedessammdev-hub)
