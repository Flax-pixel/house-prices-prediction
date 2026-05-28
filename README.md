# House Prices Prediction

An XGBoost regressor predicting house sale prices on the Ames Housing dataset, achieving R²=0.92 and RMSE of ~$23,800 through feature engineering and a full preprocessing pipeline.

---

## Motivation

A regression project exploring how well machine learning can predict house prices using structural, quality, and location features — with a focus on feature engineering and preprocessing on a high-dimensional dataset.

---

## Model Performance

| Metric | Value |
|---|---|
| R² | 0.92 |
| RMSE | ~$23,800 |

---

## Feature Engineering

| Feature | Description |
|---|---|
| `TotalSF` | Total square footage across all floors |
| `Qual_SF` | Overall quality score × total square footage |
| `TotalBathrooms` | Sum of all bathroom types |
| `HouseAge` | Year sold minus year built |

These engineered features ranked among the top predictors by feature importance.

---

## Preprocessing Pipeline

- Median imputation for missing numeric values
- One-hot encoding of 43 categorical columns (252 total columns after encoding)
- Feature selection by importance threshold — drops low-signal features
- Train/test split with no data leakage

---

## Tech Stack

- **Model:** XGBoost Regressor
- **Dataset:** Ames Housing (Kaggle)
- **Language:** Python
- **Libraries:** pandas, numpy, scikit-learn, xgboost

---

## Project Structure

```
house-prices-prediction/
│
├── house_prices.py       # Main script — preprocessing, feature engineering, model training
├── train.csv             # Training data
├── test.csv              # Test data
├── data_description.txt  # Feature descriptions
└── README.md
```

---

## Setup

**1. Clone the repo:**
```bash
git clone https://github.com/Flax-pixel/house-prices-prediction.git
cd house-prices-prediction
```

**2. Install dependencies:**
```bash
pip install pandas numpy scikit-learn xgboost
```

**3. Run the script:**
```bash
python house_prices.py
```

---

## Key Findings

- `TotalSF` and `Qual_SF` were the strongest predictors — size and quality dominate price
- `OverallQual` (overall material and finish quality) was the most important raw feature
- `HouseAge` showed a clear negative relationship with price
- Feature engineering meaningfully improved model performance over using raw features alone

---

## Built With

Python · XGBoost · pandas · scikit-learn
