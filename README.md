# 🚗 Car Price Prediction Model

An end-to-end machine learning pipeline that predicts car prices from vehicle specifications, built on the classic **UCI Automobile Dataset** (205 vehicles, 26 attributes).

The final model — a tuned **Gradient Boosting Regressor** — achieves:

| Metric | Value |
|---|---|
| Test R² | ~0.95 |
| Mean Absolute Error | ~$1,600 |
| RMSE | ~$2,450 |
| Mean % Error | ~10% |

---

## 💼 Business Problem

Pricing a used or new car correctly is a high-stakes decision for several players in the automotive market:

- **Dealerships & resellers** need to price inventory competitively — price too high and cars sit unsold, price too low and margin is left on the table.
- **Online marketplaces** (e.g. classifieds, trade-in platforms) need to give buyers and sellers an instant, trustworthy price estimate instead of relying on manual appraisal.
- **Insurance & lending companies** need a defensible estimate of a vehicle's market value to set premiums or loan-to-value ratios.
- **Manufacturers** benefit from understanding which specifications (engine size, weight, fuel economy, etc.) most strongly influence what the market is willing to pay, to inform product and pricing strategy.

**The business question this project answers:**
> *Given a vehicle's specifications (dimensions, engine, fuel economy, body style, etc.), can we reliably predict its market price — and which specifications matter most?*

**Why this matters:** a model with ~10% average error and R² ≈ 0.95 means predicted prices are close enough to real market prices to be used as a starting point for pricing decisions, flagging outliers (over/underpriced listings), or building an automated valuation tool — reducing reliance on manual, inconsistent appraisal.

**Key business takeaway:** curb weight and engine size are the dominant price drivers, followed by horsepower and fuel economy — confirming that size/performance, not brand alone, are the primary levers buyers pay for in this market.

---

## 📁 Project Structure

```
.
├── Price_Prediction_Automobile.ipynb   # Main notebook — full pipeline, step by step
├── Automobile_Dataset.xlsx             # Raw dataset (UCI Automobile Dataset)
├── final_car_price_model.pkl           # Trained model pipeline (saved with joblib)
├── requirements.txt                    # Python dependencies
└── README.md
```

---

## 🔍 Pipeline Overview

The notebook walks through six stages:

1. **Reading & Inspecting Data** — load the raw Excel file, check shape, dtypes, and spot data-quality issues (e.g. `"?"` used as a missing-value placeholder).
2. **Updating & Cleaning Data** — convert `"?"` to `NaN`, impute missing values (median for numeric columns, mode for categorical), and convert word-based counts (`"four"`, `"six"`) to integers.
3. **Data Selection & Preprocessing** — correlation analysis to pick informative features, standard-scale numeric features, one-hot encode categoricals, and split into train/test sets.
4. **Model Development & Evaluation** — train and compare five regressors (Linear, Ridge, Lasso, Random Forest, Gradient Boosting) using 5-fold cross-validation.
5. **Hyperparameter Tuning** — grid search over Random Forest and Gradient Boosting to find the best-performing configuration.
6. **Model Prediction** — evaluate the final model on unseen test data, visualize actual-vs-predicted prices and residuals, inspect feature importance, and demonstrate a prediction on a new, hypothetical car.

### Key Insights

- **Curb weight** and **engine size** are the strongest price drivers, followed by horsepower and fuel economy (highway/city mpg).
- Highway/city mpg are negatively correlated with price — smaller, more fuel-efficient cars tend to be cheaper.

---

## 🛠️ Tech Stack

- Python (pandas, numpy, scikit-learn)
- matplotlib / seaborn for visualization
- joblib for model persistence
- Jupyter Notebook

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/<your-username>/car-price-prediction.git
cd car-price-prediction

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook Price_Prediction_Automobile.ipynb
```

### Using the trained model directly

```python
import joblib

model = joblib.load("final_car_price_model.pkl")
prediction = model.predict(your_input_dataframe)
```

---

## 📊 Dataset

Source: [UCI Machine Learning Repository — Automobile Data Set](https://archive.ics.uci.edu/dataset/10/automobile)

205 instances, 26 attributes covering specifications (engine size, dimensions, weight, mpg, etc.), risk rating, and price.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
