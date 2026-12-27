import json
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())

COMMODITY = CONFIG["commodity"]
STATE = CONFIG["state"].replace(" ", "_")
PROCESSED_FOLDER = PROJECT_FOLDER / CONFIG["processed_folder"]
PRICES_FILE = PROCESSED_FOLDER / f"{COMMODITY}_{STATE}.csv"

prices = pd.read_csv(PRICES_FILE, parse_dates=["arrival_date"])
markets = prices.groupby("market")["arrival_date"].agg(["min", "max", "nunique"])
print(markets.sort_index().to_string())