import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from demand_model_baseline import (
    CHECK_PERIODS,
    COMMODITY,
    DEMAND_FILE,
    add_simple_guesses,
    load_daily_sales,
    score,
    select_period,
)

ALL_ITEMS_FILE = DEMAND_FILE.parent / "all_items_demand.csv"
FINAL_PERIODS = [("2023 Jan-Jun", "2023-01-01", "2023-06-30")]

WEEK = 7
MONTH = 28
DAYS_IN_YEAR = 365
PRICE_CHANGES = [-0.20, -0.10, 0.0, 0.10, 0.20]
SHOP_CLUES = ["shop_yesterday_vs_week", "shop_week_vs_month"]
METHODS = ["all_items", "all_items_shop", "average"]

MODEL_SETTINGS = {
    "objective": "regression_l1",
    "n_estimators": 150,
    "learning_rate": 0.03,
    "num_leaves": 5,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbose": -1,
}

ALL_ITEMS_SETTINGS = {
    **MODEL_SETTINGS,
    "n_estimators": 300,
    "num_leaves": 15,
    "min_child_samples": 200,
}


# Rolling average for past prices
def add_recent_averages(daily):
    known = daily.set_index("date").asfreq("D").shift(1)
    averages = pd.DataFrame(
        {
            "week_price": known["price"].rolling(WEEK, min_periods=1).mean(),
            "month_price": known["price"].rolling(MONTH, min_periods=1).mean(),
            "week_cost": known["cost"].rolling(WEEK, min_periods=1).mean(),
            "month_sales": known["kg_sold"].rolling(MONTH, min_periods=1).mean(),
        }
    )
    return daily.merge(averages, left_on="date", right_index=True)


# Total weight of all items sold and gives past averages
def measure_shop_sales(all_items):
    known = all_items.groupby("date")["kg_sold"].sum().asfreq("D").shift(1)
    return pd.DataFrame(
        {
            "shop_yesterday": known,
            "shop_week": known.rolling(WEEK, min_periods=1).mean(),
            "shop_month": known.rolling(MONTH, min_periods=1).mean(),
        }
    )


# Prepares the data for one day 
def prepare_days(daily, shop_sales):
    days = add_recent_averages(add_simple_guesses(daily))
    return days.merge(shop_sales, left_on="date", right_index=True)


# Prepare each day for each item
def prepare_all_items(all_items, shop_sales):
    return pd.concat(
        [
            prepare_days(daily.drop(columns="item_code"), shop_sales)
            for _, daily in all_items.groupby("item_code")
        ]
    )


# Build the clues for each day 
def build_clues(days, price):
    year_position = 2 * np.pi * days["date"].dt.day_of_year / DAYS_IN_YEAR
    return pd.DataFrame(
        {
            "price_vs_week": np.log(price / days["week_price"]),
            "price_vs_month": np.log(price / days["month_price"]),
            "markup": price / days["cost"] - 1,
            "cost_vs_week": np.log(days["cost"] / days["week_cost"]),
            "yesterday_vs_week": np.log(days["yesterday"] / days["last_7_days"]),
            "weekday_vs_week": np.log(days["same_weekday"] / days["last_7_days"]),
            "week_vs_month": np.log(days["last_7_days"] / days["month_sales"]),
            "shop_yesterday_vs_week": np.log(days["shop_yesterday"] / days["shop_week"]),
            "shop_week_vs_month": np.log(days["shop_week"] / days["shop_month"]),
            "day_of_week": days["date"].dt.day_of_week,
            "season_sin": np.sin(year_position),
            "season_cos": np.cos(year_position),
        }
    )


# Trains to find how far the current day is from past averages
def train_model(days, clue_names, settings=MODEL_SETTINGS):
    target = np.log(days["kg_sold"] / days["last_7_days"])
    clues = build_clues(days, days["price"])[clue_names]
    return LGBMRegressor(**settings).fit(clues, target)


# Turns the finding into sales data 
def predict_sales(model, days, price, clue_names):
    clues = build_clues(days, price)[clue_names]
    return days["last_7_days"] * np.exp(model.predict(clues))


# Trains 3 models (on 1 commodity, all commodity, using clues) while testing, only the last one is kept 
def train_models(own_days, all_days):
    clue_names = list(build_clues(own_days, own_days["price"]).columns)
    basic_clues = [clue for clue in clue_names if clue not in SHOP_CLUES]
    return {
        "one_item": (train_model(own_days, clue_names), clue_names),
        "all_items": (train_model(all_days, basic_clues, ALL_ITEMS_SETTINGS), basic_clues),
        "all_items_shop": (train_model(all_days, clue_names, ALL_ITEMS_SETTINGS), clue_names),
    }


# Getting the predictions from all the models
def predict_all_methods(models, days, price):
    predictions = pd.DataFrame(
        {
            name: predict_sales(model, days, price, clue_names)
            for name, (model, clue_names) in models.items()
        }
    )
    predictions["average"] = predictions[["one_item", "all_items_shop"]].mean(axis=1)
    return predictions[METHODS]


# Checking during the training 
def check_period(daily, all_items, name, start, end):
    test = select_period(daily, start, end)
    models = train_models(daily[daily["date"] < start], all_items[all_items["date"] < start])

    results = pd.DataFrame(
        {"period": name, "actual": test["kg_sold"], "baseline": test["last_7_days"]}
    )
    results = results.join(predict_all_methods(models, test, test["price"]))
    for change in PRICE_CHANGES:
        changed = predict_all_methods(models, test, test["price"] * (1 + change))
        results = results.join(changed.add_suffix(f" {change:+.0%}"))
    return results


# Error in prediction
def score_methods(predictions):
    errors = {
        method: score(predictions["actual"], predictions[method])["error_percent"]
        for method in ["baseline", *METHODS]
    }
    return pd.Series({"days": len(predictions), **errors})


# Works out sales vs price change
def summarise_price_effect(predictions):
    effect = {}
    for method in METHODS:
        average_kg = pd.Series(
            {
                f"{change:+.0%}": predictions[f"{method} {change:+.0%}"].mean()
                for change in PRICE_CHANGES
            }
        )
        effect[method] = (average_kg / average_kg["+0%"] - 1) * 100
    return pd.DataFrame(effect)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true")
    periods = FINAL_PERIODS if parser.parse_args().final_test else CHECK_PERIODS

    all_items = pd.read_csv(ALL_ITEMS_FILE, parse_dates=["date"])
    shop_sales = measure_shop_sales(all_items)
    daily = prepare_days(load_daily_sales(), shop_sales)
    all_items = prepare_all_items(all_items, shop_sales)
    predictions = pd.concat([check_period(daily, all_items, *period) for period in periods])

    results = pd.DataFrame(
        {name: score_methods(rows) for name, rows in predictions.groupby("period")}
    ).T
    results.loc["all"] = score_methods(predictions)
    print(f"Demand error in percent for {COMMODITY}, one day ahead")
    print(results.astype({"days": int}).round(2).to_string())

    print("\nChange in sales (percent) if the price had been different:")
    print(summarise_price_effect(predictions).round(1).to_string())


if __name__ == "__main__":
    main()