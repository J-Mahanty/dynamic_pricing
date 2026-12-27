import json 

from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())

COMMODITY = CONFIG["commodity"]
STATE = CONFIG["state"].replace(" ", "_")
MARKET = CONFIG["products"][COMMODITY]["market"]

MARKET_SUFFIX = " APMC"
PRICE_COLUMNS = ["min_price", "max_price", "modal_price"]
ROLLING_DAYS = 15
SUSPICIOUS_RATIO = 2

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = PROJECT_FOLDER / CONFIG["processed_folder"]
PRICES_FILE = PROCESSED_FOLDER / f"{COMMODITY}_{STATE}.csv"
CLEAN_FILE = PROCESSED_FOLDER / f"{COMMODITY}_clean.csv"

# Read the file and returns only the current market
def load_market(path):
    prices = pd.read_csv(path, parse_dates=["arrival_date"])
    prices["market"] = prices["market"].str.strip().str.removesuffix(MARKET_SUFFIX)
    return prices[prices["market"] == MARKET]

# Shows the first date, last date and number of days for each type of commodity 
def summarise_varieties(prices):
    summary = prices.groupby("variety")["arrival_date"].agg(["min", "max", "nunique"])
    return summary.sort_values("nunique", ascending=False)

# Removes invalid prices
def remove_invalid_prices(prices):
    is_positive = (prices[PRICE_COLUMNS] > 0).all(axis=1)
    is_in_range = prices["modal_price"].between(prices["min_price"], prices["max_price"])
    return prices[is_positive & is_in_range]

# Days having multiple prices are reduced to one
def to_daily_prices(prices):
    return prices.groupby("arrival_date")["modal_price"].median().reset_index()

# Finding any anamolies
def find_suspicious_prices(daily):
    recent_median = daily["modal_price"].rolling(ROLLING_DAYS).median().shift(1)
    ratio = daily["modal_price"] / recent_median
    is_suspicious = (ratio > SUSPICIOUS_RATIO) | (ratio < 1 / SUSPICIOUS_RATIO)
    return daily.assign(recent_median=recent_median)[is_suspicious]


def main():
    market_prices = load_market(PRICES_FILE)
    if market_prices.empty:
        raise SystemExit(f"No rows found for {MARKET}")

    varieties = summarise_varieties(market_prices)
    print(f"Varieties in {MARKET}:")
    print(varieties.to_string())

    variety = varieties.index[0]
    variety_prices = market_prices[market_prices["variety"] == variety]
    valid_prices = remove_invalid_prices(variety_prices)
    daily = to_daily_prices(valid_prices)
    daily.to_csv(CLEAN_FILE, index=False)

    print(f"\nVariety used: {variety}")
    print(f"Rows for this variety: {len(variety_prices)}")
    print(f"Invalid rows removed: {len(variety_prices) - len(valid_prices)}")
    print(f"Days saved: {len(daily)}")
    print(f"Longest gap in days: {daily['arrival_date'].diff().dt.days.max():.0f}")
    print(f"Lowest and highest price: {daily['modal_price'].min()}, {daily['modal_price'].max()}")

    suspicious = find_suspicious_prices(daily)
    print(f"\nSuspicious prices to check: {len(suspicious)}")
    print(suspicious.to_string(index=False))


if __name__ == "__main__":
    main()