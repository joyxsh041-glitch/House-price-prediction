# House Price Prediction

A machine learning project that predicts house sale prices from features such as living area, bedrooms, bathrooms, condition, year built and city. It covers the full workflow: exploring messy real-world data, cleaning it, building a regression model and measuring how well it performs.

## Project overview

- **Goal:** predict the sale price of a house (a number) from its features.
- **Type of problem:** supervised learning, regression.
- **Model:** Linear Regression (scikit-learn).
- **Result:** R² of **0.67** with an average error of about **$130,000**.

## Dataset

- **Source:** [House price prediction](https://www.kaggle.com/) on Kaggle (file `data.csv`)
- **Size:** 4,600 house sales, 18 columns
- **Target column:** `price`
- **Period:** sales from mid-2014

| Column | Meaning |
|---|---|
| `date` | Date of sale |
| `price` | Sale price (target) |
| `bedrooms`, `bathrooms` | Number of bedrooms and bathrooms |
| `sqft_living`, `sqft_lot` | Interior living area and land size (sq ft) |
| `floors` | Number of floors |
| `waterfront` | 1 if on the waterfront, else 0 |
| `view` | View quality, 0 to 4 |
| `condition` | Condition of the house, 1 to 5 |
| `sqft_above`, `sqft_basement` | Area above ground and in the basement |
| `yr_built`, `yr_renovated` | Year built and year renovated (0 = never) |
| `city`, `statezip` | Location |
| `sale_year`, `house_age` | Created during cleaning (sale year, and sale year minus year built) |

## What I did

1. **Explored** the data in Google Sheets using filters and sorting, and found invalid rows.
2. **Cleaned** the data in Python (pandas):
   - Removed 49 rows with a price of 0 (invalid sales)
   - Removed 2 extreme outliers (for example, a 1,180 sq ft house priced at $26.59 million)
   - Converted `date` to a proper date type and created `sale_year` and `house_age`
   - Final cleaned dataset: **4,547 rows**
3. **Built a baseline model** using only numeric columns: R² 0.59, average error $166k.
4. **Improved the model** by one-hot encoding `city`: R² 0.67, average error $130k.

## Results

| Model | R² score | Average error |
|---|---|---|
| Linear Regression, numeric features only | 0.59 | $166,000 |
| Linear Regression, plus city | **0.67** | **$130,000** |

Evaluation used an 80/20 train-test split (`random_state=42`), so scores are measured on houses the model never saw during training.

**What the numbers mean:** the model explains about 67% of the variation in house prices. A typical prediction is about $130k away from the real price. That is reasonable for a simple baseline, but houses vary a lot in price, so there is room to improve.

## Key lesson

My first model scored only R² 0.06. The cause was 49 rows with a price of 0 that were still in the data. Removing them raised the score to 0.59. Bad data hurts a model more than a weak algorithm does.

## How to run it

### Option 1: Google Colab (easiest, nothing to install)

1. Download `house_price_prediction.ipynb` and `cleaned_house_data.csv` from this repository.
2. Go to [colab.research.google.com](https://colab.research.google.com) and choose **File, then Upload notebook**.
3. In the Files panel on the left, upload `cleaned_house_data.csv`.
4. Click **Runtime, then Run all**.

### Option 2: Run locally

```bash
git clone https://github.com/joyxsh041-glitch/House-price-prediction.git
cd House-price-prediction
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook house_price_prediction.ipynb
```

### Minimal code to reproduce the final model

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("cleaned_house_data.csv")

X = pd.get_dummies(df.drop(columns=["price", "date", "statezip"]), columns=["city"], drop_first=True)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

print("R2 score:", r2_score(y_test, pred))
print("Average error ($):", mean_absolute_error(y_test, pred))
```

## Repository contents

- `house_price_prediction.ipynb`: full notebook with code and outputs
- `cleaned_house_data.csv`: cleaned dataset
- `README.md`: this file

## Tools used

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Google Colab, Google Sheets

## Limitations and future work

- Linear regression assumes straight-line relationships, so prices of very expensive houses are predicted less accurately.
- The data covers only a few months of sales, so the model does not capture long-term market trends.
- Next steps: try Random Forest or Gradient Boosting, predict the log of price, and add more location features.
