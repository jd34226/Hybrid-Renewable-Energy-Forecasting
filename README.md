# Hybrid Renewable Energy Forecasting

A machine-learning-based project that forecasts solar radiation and wind speed to identify suitable renewable energy resources for the next 24 hours.

## Overview

This project uses historical hourly weather data from the **NASA POWER API** to predict solar radiation and wind speed. Separate Random Forest Regression models are trained to forecast resource availability, followed by a threshold-based hybrid recommendation system.

## Key Features

- Historical solar and wind data collection.
- Data cleaning and preprocessing.
- Solar radiation and wind speed prediction using Random Forest Regression.
- Recursive 24-hour forecasting.
- Hybrid resource suitability recommendations.
- Prediction visualizations and performance evaluation.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- NASA POWER API

## Project Outputs

The system generates:

- `cleaned_energy_dataset.csv` – Preprocessed historical data.
- `next_day_predictions.csv` – Next 24-hour predictions.
- `solar_prediction.png` – Solar forecasting visualization.
- `wind_prediction.png` – Wind forecasting visualization.
- `hybrid_recommendations.png` – Hybrid suitability recommendations.

## Note

The recommendations are based on predefined solar radiation and wind speed thresholds. They indicate resource suitability rather than actual electricity generation or physical energy optimization.
