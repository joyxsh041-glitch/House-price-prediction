# House Price Prediction

Predicting house prices from features such as size, bedrooms and location.

## Dataset
4,600 house sales records (Kaggle: "House price prediction").

## What I did
1. Explored the data in Google Sheets and found invalid rows.
2. Cleaned it: removed 49 zero-price rows, 2 extreme outliers and duplicates.
3. Built a linear regression baseline (R² 0.59, average error $166k).
4. Added city as a feature, improving to R² 0.67 (average error $130k).

## Tools
Python, pandas, scikit-learn, Google Colab

## Files
- `house_price_prediction.ipynb`: full code and outputs
- `cleaned_house_data.csv`: cleaned dataset
