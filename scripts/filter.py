import json 

from pathlib import Path 
import pandas as pd 

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())

RAW_FOLDER = PROJECT_FOLDER / CONFIG["cost_data_folder"]
PROCESSED_FOLDER = PROJECT_FOLDER / CONFIG["processed_folder"]
YEARS = range(CONFIG["first_year"], CONFIG["last_year"] + 1)
STATE = CONFIG["state"]
STATE_NAME = STATE.replace(" ", "_")
COMMODITY = CONFIG["commodity"]
CHUNK_SIZE = 1_000_000

# Finds all occurrences of 'West Bengal', Ignore case
def matches(column, value):
    return column.str.strip().str.lower() == value


# Loads 1 million rows at a time from each files, keeps the lines of the state required
def load_state(path):
    chunks = pd.read_csv(path, dtype=str, chunksize=CHUNK_SIZE)
    prices = pd.concat([chunk[matches(chunk["State"], STATE)] for chunk in chunks])
    return prices.rename(columns=str.lower)

# Takes the year from the first 4 digits and prints the rows involving the commodity 
def print_summary(prices):
    summary = prices.groupby(prices["arrival_date"].str[:4]).agg(
        rows=("market", "size"), markets=("market", "nunique")
    )
    print(summary.rename_axis("year"))


# Loads and writes to file
def main():
    yearly_prices = []
    for year in YEARS:
        path = RAW_FOLDER / f"{year}.csv"
        if not path.exists():
            print(f"Missing: {path.name}")
            continue
        print(f"Reading {path.name}")
        yearly_prices.append(load_state(path))

    if not yearly_prices:
        raise SystemExit(f"No yearly files found in {RAW_FOLDER}")

    state_prices = pd.concat(yearly_prices).sort_values(["arrival_date", "market"])
    commodity_prices = state_prices[matches(state_prices["commodity"], COMMODITY)]

    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)
    state_prices.to_csv(PROCESSED_FOLDER / f"{STATE_NAME}.csv", index=False)
    commodity_prices.to_csv(PROCESSED_FOLDER / f"{COMMODITY}_{STATE_NAME}.csv", index=False)

    print_summary(commodity_prices)


if __name__ == "__main__":
    main()