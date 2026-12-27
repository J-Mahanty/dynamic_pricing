from pathlib import Path
import json
import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())

COMMODITY = CONFIG["commodity"]
HORIZONS = [1, 7, 14]
TEST_START = CONFIG["test_start"]
TEST_END = CONFIG["test_end"]
CLEAN_FILE = PROJECT_FOLDER / CONFIG["processed_folder"] / f"{COMMODITY}_clean.csv"

# Offsets the prices by 1, In order to compare today's and tomorrows prices side by side
def add_future_price(daily, horizon):
    future = daily.rename(columns={"modal_price": "future_price"})
    future["arrival_date"] = future["arrival_date"] - pd.Timedelta(days=horizon)
    return daily.merge(future, on="arrival_date")

# Narrowing all the dates down to only the dates set for testing
def select_test_period(prices, horizon):
    last_forecast_date = pd.Timestamp(TEST_END) - pd.Timedelta(days=horizon)
    return prices[prices["arrival_date"].between(TEST_START, last_forecast_date)]

# Calculating an error percentage 
def score(actual, predicted):
    error = (actual - predicted).abs()
    return {
        "average_error": error.mean(),
        "average_error_percent": (error / actual).mean() * 100,
    }

# Test between what is predicted and what actually happened 
def score_baseline(daily, horizon):
    test = select_test_period(add_future_price(daily, horizon), horizon)
    return {
        "days_ahead": horizon,
        "forecasts": len(test),
        **score(test["future_price"], test["modal_price"]),
    }


def main():
    daily = pd.read_csv(CLEAN_FILE, parse_dates=["arrival_date"])
    results = pd.DataFrame([score_baseline(daily, horizon) for horizon in HORIZONS])
    print(results.round(2).to_string(index=False))


if __name__ == "__main__":
    main()