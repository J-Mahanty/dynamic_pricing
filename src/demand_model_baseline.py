import json
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())

COMMODITY = CONFIG["commodity"]
DEMAND_FILE = PROJECT_FOLDER / CONFIG["processed_folder"] / f"{COMMODITY}_demand.csv"

CHECK_PERIODS = [
    ("2021 Jul-Dec", "2021-07-01", "2021-12-31"),
    ("2022 Jan-Jun", "2022-01-01", "2022-06-30"),
    ("2022 Jul-Dec", "2022-07-01", "2022-12-31"),
]
SAME_WEEKDAY_LAGS = [7, 14, 21, 28]
RECENT_DAYS = 7


# Load the daily sales files
def load_daily_sales():
    return pd.read_csv(DEMAND_FILE, parse_dates=["date"])


# A simple average of the values
def add_simple_guesses(daily):
    kg_sold = daily.set_index("date")["kg_sold"].asfreq("D")
    same_weekdays = pd.concat([kg_sold.shift(days) for days in SAME_WEEKDAY_LAGS], axis=1)
    known_sales = kg_sold.shift(1)

    guesses = pd.DataFrame(
        {
            "yesterday": known_sales.ffill(),
            "last_7_days": known_sales.rolling(RECENT_DAYS, min_periods=1).mean(),
            "same_weekday": same_weekdays.mean(axis=1),
        }
    )
    return daily.merge(guesses, left_on="date", right_index=True).dropna()


# Error between actual and predicted 
def score(actual, predicted):
    error = (actual - predicted).abs()
    return {
        "average_error_kg": error.mean(),
        "error_percent": error.sum() / actual.sum() * 100,
    }


# Selecting a time span 
def select_period(daily, start, end):
    return daily[daily["date"].between(start, end)]


# Scores all the guesses
def score_guesses(daily):
    guesses = ["yesterday", "last_7_days", "same_weekday"]
    errors = {
        guess: score(daily["kg_sold"], daily[guess])["error_percent"] for guess in guesses
    }
    return pd.Series({"days": len(daily), **errors})


def main():
    daily = add_simple_guesses(load_daily_sales())
    periods = {name: select_period(daily, start, end) for name, start, end in CHECK_PERIODS}

    results = pd.DataFrame({name: score_guesses(rows) for name, rows in periods.items()}).T
    results.loc["all"] = score_guesses(pd.concat(periods.values()))
    print(f"Demand error in percent for {COMMODITY}, one day ahead")
    print(results.astype({"days": int}).round(2).to_string())


if __name__ == "__main__":
    main()