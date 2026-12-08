import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. LOCATION AND DATASET
latitude = <LATITUDE>
longitude = <LONGITUDE>

start_date = "<START_DATE-YYYYMMDD>"
end_date = "<END_DATE-YYYYMMDD>"

url = "https://power.larc.nasa.gov/api/temporal/hourly/point"

params = {
    "parameters": "ALLSKY_SFC_SW_DWN,WS10M,T2M",
    "community": "RE",
    "longitude": longitude,
    "latitude": latitude,
    "start": start_date,
    "end": end_date,
    "format": "JSON",
    "time-standard": "LST"
}

# 2. DOWNLOAD DATA

print("Downloading energy data...")

response = requests.get(url, params=params, timeout=180)
response.raise_for_status()

data = response.json()["properties"]["parameter"]

df = pd.DataFrame({
    "Solar": pd.Series(data["ALLSKY_SFC_SW_DWN"]),
    "Wind": pd.Series(data["WS10M"]),
    "Temperature": pd.Series(data["T2M"])
})

df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
df.index.name = "DateTime"

df.to_csv("raw_energy_dataset.csv")

print("Raw dataset downloaded:", len(df), "records")

# 3. CLEAN DATA

df = df.apply(pd.to_numeric, errors="coerce")
df.replace(-999, np.nan, inplace=True)

df = df.resample("h").mean()
df = df.interpolate(method="time", limit=3)
df.dropna(inplace=True)

df = df[
    (df["Solar"] >= 0) &
    (df["Wind"] >= 0) &
    (df["Wind"] <= 60)
]

df.to_csv("cleaned_energy_dataset.csv")

print("Cleaned dataset saved!")
print("Available records:", len(df))
print("Date range:", df.index.min(), "to", df.index.max())

if len(df) < 200:
    raise ValueError("Insufficient data for model training.")

# 4. PREPARE MODEL FEATURES

def prepare_data(series, lag_hours):

    X = pd.DataFrame(index=series.index)

    X["Hour"] = series.index.hour
    X["Day"] = series.index.dayofyear
    X["Month"] = series.index.month

    for lag in lag_hours:
        X[f"Previous_{lag}h"] = series.shift(lag)

    X["Average_24h"] = series.shift(1).rolling(24).mean()

    dataset = X.copy()
    dataset["Target"] = series
    dataset.dropna(inplace=True)

    return dataset.drop(columns="Target"), dataset["Target"]

# 5. SOLAR MODEL

solar_lag_hours=[24, 48, 168]

print("\nTraining Solar Prediction Model...")

X_solar, y_solar = prepare_data(df["Solar"],lag_hours=solar_lag_hours)

solar_split = int(len(X_solar) * 0.8)

solar_model = RandomForestRegressor(
    n_estimators=50,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

solar_model.fit(X_solar.iloc[:solar_split], y_solar.iloc[:solar_split])

solar_test = solar_model.predict(X_solar.iloc[solar_split:])

solar_mae = mean_absolute_error(y_solar.iloc[solar_split:], solar_test)
solar_rmse = np.sqrt(mean_squared_error(y_solar.iloc[solar_split:], solar_test))
solar_accuracy = max(0, (1 - solar_mae / max(np.mean(np.abs(y_solar.iloc[solar_split:])), 0.000001)) * 100)

# 6. WIND MODEL

wind_lag_hours=[1, 6, 12, 24, 48]

print("\nTraining Wind Prediction Model...")

X_wind, y_wind = prepare_data(df["Wind"],lag_hours=wind_lag_hours)

wind_split = int(len(X_wind) * 0.8)

wind_model = RandomForestRegressor(
    n_estimators=50,
    max_depth=12,
    min_samples_split=2,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

wind_model.fit(X_wind.iloc[:wind_split], y_wind.iloc[:wind_split])

wind_test = wind_model.predict(X_wind.iloc[wind_split:])

wind_mae = mean_absolute_error(y_wind.iloc[wind_split:], wind_test)
wind_rmse = np.sqrt(mean_squared_error(y_wind.iloc[wind_split:], wind_test))
wind_accuracy = max(0, (1 - wind_mae / max(np.mean(np.abs(y_wind.iloc[wind_split:])), 0.000001)) * 100)


# 7. PREDICT NEXT 24 HOURS

def predict_next_day(model, series, lag_hours):

    history = series.copy()
    predictions = []

    for i in range(24):

        next_time = history.index[-1] + pd.Timedelta(hours=1)

        features = {
            "Hour": next_time.hour,
            "Day": next_time.dayofyear,
            "Month": next_time.month
        }

        for lag in lag_hours:
            features[f"Previous_{lag}h"] = history.iloc[-lag]

        features["Average_24h"] = history.iloc[-24:].mean()

        value = model.predict(pd.DataFrame([features]))[0]
        value = max(0, value)

        predictions.append(value)
        history.loc[next_time] = value

    return predictions


solar_predictions = predict_next_day(solar_model, df["Solar"], lag_hours=solar_lag_hours)
wind_predictions = predict_next_day(wind_model, df["Wind"], lag_hours=wind_lag_hours)

future_dates = pd.date_range(
    start=df.index[-1] + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

# CONFIGURABLE THRESHOLDS

SOLAR_THRESHOLD = <SOLAR_THRESHOLD> # W/m²
WIND_THRESHOLD = <WIND_THRESHOLD> # m/s

SOLAR_NORMALIZATION = <SOLAR_NORMALIZATION> # W/m²
WIND_NORMALIZATION = <WIND_NORMALIZATION> # m/s

# 8. HYBRID ENERGY RECOMMENDATIONS

results = pd.DataFrame(index=future_dates)
results.index.name = "DateTime"

results["Solar_Radiation"] = solar_predictions
results["Wind_Speed"] = wind_predictions

results["Solar_Score"] = np.clip(
    results["Solar_Radiation"] / SOLAR_NORMALIZATION, 0, 1
)

results["Wind_Score"] = np.clip(
    results["Wind_Speed"] / WIND_NORMALIZATION, 0, 1
)

results["Recommendation"] = np.where(
    (results["Solar_Radiation"] < SOLAR_THRESHOLD) &
    (results["Wind_Speed"] < WIND_THRESHOLD),
    "Low Availability",
    np.where(
        results["Solar_Score"] >= results["Wind_Score"],
        "Solar Energy",
        "Wind Energy"
    )
)

results.to_csv("next_day_predictions.csv")

print("\nNEXT 24-HOUR PREDICTIONS")
print(results.round(2).to_string())


# 9. GENERATE GRAPHS

plt.figure(figsize=(10, 5))
plt.plot(future_dates, solar_predictions, marker="o", color="orange")
plt.title("Solar Radiation Prediction")
plt.xlabel("Date and Time")
plt.ylabel("Solar Radiation (W/m2)")
plt.xticks(
    future_dates,
    future_dates.strftime("%H:%M"),
    rotation=45
)
plt.grid()
plt.tight_layout()
plt.savefig("solar_prediction.png")
plt.show()
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(future_dates, wind_predictions, marker="o", color="skyblue")
plt.title("Wind Speed Prediction")
plt.xlabel("Date and Time")
plt.ylabel("Wind Speed (m/s)")
plt.xticks(
    future_dates,
    future_dates.strftime("%H:%M"),
    rotation=45
)
plt.grid()
plt.tight_layout()
plt.savefig("wind_prediction.png")
plt.show()
plt.close()

hours = np.arange(24)
width = 0.4

plt.figure(figsize=(12, 6))

plt.bar(
    hours - width / 2,
    results["Solar_Score"],
    width,
    label="Solar Suitability",
    color="orange"
)

plt.bar(
    hours + width / 2,
    results["Wind_Score"],
    width,
    label="Wind Suitability",
    color="skyblue"
)

for i, recommendation in enumerate(results["Recommendation"]):

    if recommendation == "Solar Energy":
        marker = "Solar"
    elif recommendation == "Wind Energy":
        marker = "Wind"
    else:
        marker = "Low"

    plt.text(
        i,
        -0.05,
        marker,
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold"
    )

plt.title("Hybrid Solar-Wind Energy Comparison")
plt.xlabel("Forecast Hour")
plt.ylabel("Resource Suitability Score")
plt.xticks(hours, future_dates.strftime("%H:%M"), rotation=45)

plt.ylim(-0.1, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig("hybrid_recommendations.png")
plt.show()
plt.close()

# 10. FINAL SUMMARY

solar_average = y_solar.iloc[solar_split:].mean()
wind_average = y_wind.iloc[wind_split:].mean()


print("\n========== SOLAR MODEL PERFORMANCE ==========")
print("Average Actual Solar Radiation:",
      round(solar_average, 2), "W/m²")
print("MAE:", round(solar_mae, 2), "W/m²")
print("RMSE:", round(solar_rmse, 2), "W/m²")
print("WAPE-Based Forecast Score:",
      round(solar_accuracy, 2), "%")

print("\n========== WIND MODEL PERFORMANCE ==========")
print("Average Actual Wind Speed:",
      round(wind_average, 2), "m/s")
print("MAE:", round(wind_mae, 2), "m/s")
print("RMSE:", round(wind_rmse, 2), "m/s")
print("WAPE-Based Forecast Score:",
      round(wind_accuracy, 2), "%")
