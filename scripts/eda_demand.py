import json
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_FOLDER / "config.json").read_text())
DEMAND_FOLDER = PROJECT_FOLDER / CONFIG["demand_data_folder"]
MIN_DAYS = 365

items = pd.read_csv(DEMAND_FOLDER / "annex1.csv")
sales = pd.read_csv(DEMAND_FOLDER / "annex2.csv")
costs = pd.read_csv(DEMAND_FOLDER / "annex3.csv")

sales = sales[sales["Sale or Return"] == "sale"].rename(
    columns={"Quantity Sold (kilo)": "kg", "Unit Selling Price (RMB/kg)": "price"}
)
sales["revenue"] = sales["kg"] * sales["price"]

daily = sales.groupby(["Item Code", "Date"], as_index=False)[["kg", "revenue"]].sum()
daily["price"] = daily["revenue"] / daily["kg"]
daily = daily.merge(costs, on=["Item Code", "Date"]).merge(items, on="Item Code")
daily["markup"] = (daily["price"] / daily["Wholesale Price (RMB/kg)"] - 1) * 100

by_item = daily.groupby("Item Name")
summary = pd.DataFrame(
    {
        "days_sold": by_item.size(),
        "kg_per_day": by_item["kg"].mean(),
        "different_prices": by_item["price"].agg(lambda price: price.round(1).nunique()),
        "low_markup": by_item["markup"].quantile(0.1),
        "usual_markup": by_item["markup"].median(),
        "high_markup": by_item["markup"].quantile(0.9),
    }
)
summary = summary[summary["days_sold"] >= MIN_DAYS]
print(summary.sort_values("kg_per_day", ascending=False).round(1).to_string())