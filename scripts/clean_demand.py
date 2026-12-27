import json
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())

COMMODITY = CONFIG["commodity"]
DEMAND_ITEM = CONFIG["products"][COMMODITY]["demand_item"]
DEMAND_FOLDER = PROJECT_FOLDER / CONFIG["demand_data_folder"]
DEMAND_FILE = PROJECT_FOLDER / CONFIG["processed_folder"] / f"{COMMODITY}_demand.csv"


# Annex 1 has the item code vs item name, using it to find the commodity we need and returns item code
def find_item_code():
    items = pd.read_csv(DEMAND_FOLDER / "annex1.csv")
    codes = items.loc[items["Item Name"].str.strip() == DEMAND_ITEM, "Item Code"]
    if len(codes) != 1:
        raise SystemExit(f"Expected one item called {DEMAND_ITEM}, found {len(codes)}")
    return codes.iloc[0]

# Find out the item required and their sales data from Annex 2 
def load_sales(item_code):
    sales = pd.read_csv(DEMAND_FOLDER / "annex2.csv", parse_dates=["Date"])
    is_wanted = (sales["Item Code"] == item_code) & (sales["Sale or Return"] == "sale")
    return sales[is_wanted].rename(
        columns={
            "Date": "date",
            "Quantity Sold (kilo)": "kg",
            "Unit Selling Price (RMB/kg)": "price",
            "Discount (Yes/No)": "discount",
        }
    )


# Returns the cost at which the demand was met (Annex 3)
def load_costs(item_code):
    costs = pd.read_csv(DEMAND_FOLDER / "annex3.csv", parse_dates=["Date"])
    costs = costs[costs["Item Code"] == item_code]
    return costs.set_index("Date")["Wholesale Price (RMB/kg)"]


# Converts into a table of cost vs sales for each day 
def to_daily_sales(sales, costs):
    full_price = sales[sales["discount"] == "No"]
    revenue = (full_price["kg"] * full_price["price"]).groupby(full_price["date"]).sum()
    full_price_kg = full_price.groupby("date")["kg"].sum()

    daily = pd.DataFrame(
        {
            "price": revenue / full_price_kg,
            "cost": costs,
            "kg_sold": sales.groupby("date")["kg"].sum(),
        }
    )
    return daily.dropna().round(3).rename_axis("date").reset_index()


# Only printing the report
def print_report(daily):
    markup = (daily["price"] / daily["cost"] - 1) * 100
    report = daily[["price", "cost", "kg_sold"]].assign(markup_percent=markup)
    print(f"Item: {DEMAND_ITEM}")
    print(f"Days saved: {len(daily)}")
    print(f"First and last day: {daily['date'].min():%Y-%m-%d}, {daily['date'].max():%Y-%m-%d}")
    print(f"Longest gap in days: {daily['date'].diff().dt.days.max():.0f}")
    print(f"Days sold below cost: {(markup < 0).sum()}")
    print()
    print(report.describe().loc[["min", "25%", "50%", "75%", "max"]].round(2).to_string())
    print("\nAverage kg sold by day of the week:")
    print(daily.groupby(daily["date"].dt.day_name())["kg_sold"].mean().round(1).to_string())


def main():
    item_code = find_item_code()
    daily = to_daily_sales(load_sales(item_code), load_costs(item_code))
    daily.to_csv(DEMAND_FILE, index=False)
    print_report(daily)


if __name__ == "__main__":
    main()