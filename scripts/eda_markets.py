from pathlib import Path

import pandas as pd

COMMODITY = "potato"
STATE_NAME = "west_bengal"

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = PROJECT_FOLDER / "data" / "processed"
PRICES_FILE = PROCESSED_FOLDER / f"{COMMODITY}_{STATE_NAME}.csv"

prices = pd.read_csv(PRICES_FILE, parse_dates=["arrival_date"])
markets = prices.groupby("market")["arrival_date"].agg(["min", "max", "nunique"])
print(markets.sort_index().to_string())