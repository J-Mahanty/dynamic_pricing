import json
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())

COMMODITY = CONFIG["commodity"]
DEMAND_ITEM = CONFIG["products"][COMMODITY]["demand_item"]
DEMAND_FOLDER = PROJECT_FOLDER / CONFIG["demand_data_folder"]
DEMAND_FILE = PROJECT_FOLDER / CONFIG["processed_folder"] / f"{COMMODITY}_demand.csv"
ALL_ITEMS_FILE = PROJECT_FOLDER / CONFIG["processed_folder"] / "all_items_demand.csv"
MIN_DAYS = 180


# Annex 1 has the item code vs item name, using it to find the commodity we need and returns item code
def find_item_code():
    items = pd.read_csv(DEMAND_FOLDER / "annex1.csv")
    codes = items.loc[items["Item Name"].str.strip() == DEMAND_ITEM, "Item Code"]
    if len(codes) != 1:
        raise SystemExit(f"Expected one item called {DEMAND_ITEM}, found {len(codes)}")
    return codes.iloc[0]


# Reads all items from Annex 2
def read_all_sales():
    sales = pd.read_csv(DEMAND_FOLDER / "annex2.csv", parse_dates=["Date"])
    return sales[sales["Sale or Return"] == "sale"].rename(
        columns={
            "Date": "date",
            "Quantity Sold (kilo)": "kg",
            "Unit Selling Price (RMB/kg)": "price",
            "Discount (Yes/No)": "discount",
        }
    )


# Reads all items from Annex 3
def read_all_costs():
    return pd.read_csv(DEMAND_FOLDER / "annex3.csv", parse_dates=["Date"])


# Find out the item required and their sales data from read_all_sales()
def load_sales(all_sales, item_code):
    return all_sales[all_sales["Item Code"] == item_code]


# Returns the cost at which the demand was met from read_all_costs()
def load_costs(all_costs, item_code):
    costs = all_costs[all_costs["Item Code"] == item_code]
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


# Makes a table for every item in the shop
def make_all_items(all_sales, all_costs):
    tables = []
    for item_code, sales in all_sales.groupby("Item Code"):
        daily = to_daily_sales(sales, load_costs(all_costs, item_code))
        daily = daily[(daily[["price", "cost", "kg_sold"]] > 0).all(axis=1)]
        if len(daily) >= MIN_DAYS:
            tables.append(daily.assign(item_code=item_code))
    return pd.concat(tables)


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
    all_sales = read_all_sales()
    all_costs = read_all_costs()

    daily = to_daily_sales(load_sales(all_sales, item_code), load_costs(all_costs, item_code))
    daily.to_csv(DEMAND_FILE, index=False)
    print_report(daily)

    all_items = make_all_items(all_sales, all_costs)
    all_items.to_csv(ALL_ITEMS_FILE, index=False)
    print(f"\nAll items: {all_items['item_code'].nunique()} vegetables, {len(all_items)} rows")


if __name__ == "__main__":
    main()