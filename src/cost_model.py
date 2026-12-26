import argparse 

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from cost_model_baseline import (
    CLEAN_FILE,
    COMMODITY,
    HORIZONS,
    TEST_START,
    TEST_END,
    add_future_price,
    score,
)

STATE = "west_bengal"
MARKET_SUFFIX = " APMC"
NEARBY_MARKETS = ["Champadanga", "Sheoraphuly", "Pandua", "Bishnupur (Bankura)"]
ALL_MARKETS_FILE = CLEAN_FILE.parent / f"{COMMODITY}_{STATE}.csv"

VALIDATION_START = "2022-01-01"
VALIDATION_END = "2023-12-31"

LAG_DAYS = [1, 3, 7, 14, 30]
AVERAGE_DAYS = [7, 30, 90]
NEARBY_CHANGE_DAYS = [3, 7, 14]
NEARBY_DELAY_DAYS = 1
MAX_FILL_DAYS = 14
USUAL_GAP_DAYS = 90
DAYS_IN_YEAR = 365

MODEL_SETTINGS = {
    "objective": "regression_l1",
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbose": -1,
}


# Loads a daily price for the nearby markets
def load_nearby_prices():
    prices = pd.read_csv(ALL_MARKETS_FILE, parse_dates=["arrival_date"])
    prices["market"] = prices["market"].str.strip().str.removesuffix(MARKET_SUFFIX)
    prices = prices[prices["market"].isin(NEARBY_MARKETS) & (prices["modal_price"] > 0)]

    missing = set(NEARBY_MARKETS) - set(prices["market"])
    if missing:
        raise SystemExit(f"Markets not found: {sorted(missing)}")

    main_variety = prices.groupby("market")["variety"].agg(lambda names: names.mode()[0])
    prices = prices[prices["variety"] == prices["market"].map(main_variety)]
    return prices.pivot_table(
        index="arrival_date", columns="market", values="modal_price", aggfunc="median"
    )


# Fills missing days and converts prices to logs
def daily_log_price(daily):
    return np.log(daily.set_index("arrival_date")["modal_price"].asfreq("D").ffill())


# Prepares the table - Adjusts for the fact that Dec 31 and Jan 1 are one day apart not 1 year
def build_features(daily, horizon):
    log_price = daily_log_price(daily)
    features = pd.DataFrame(index=log_price.index)

    for days in LAG_DAYS:
        features[f"change_{days}d"] = log_price - log_price.shift(days)

    for days in AVERAGE_DAYS:
        features[f"vs_average_{days}d"] = log_price - log_price.rolling(days).mean()

    features["volatility_30d"] = log_price.diff().rolling(30).std()

    last_year = log_price.shift(DAYS_IN_YEAR)
    last_year_future = log_price.shift(DAYS_IN_YEAR - horizon)
    features["vs_last_year"] = log_price - last_year
    features["change_last_year"] = last_year_future - last_year

    year_position = 2 * np.pi * features.index.day_of_year / DAYS_IN_YEAR
    features["season_sin"] = np.sin(year_position)
    features["season_cos"] = np.cos(year_position)
    return features


# Build the nearby clues
def build_nearby_features(daily, nearby):
    log_price = daily_log_price(daily)
    nearby_log = np.log(nearby.asfreq("D").ffill(limit=MAX_FILL_DAYS))
    nearby_log = nearby_log.shift(NEARBY_DELAY_DAYS, freq="D").reindex(log_price.index)
    features = pd.DataFrame(index=log_price.index)

    for days in NEARBY_CHANGE_DAYS:
        change = nearby_log - nearby_log.shift(days)
        features[f"nearby_change_{days}d"] = change.mean(axis=1)

    gap = nearby_log.sub(log_price, axis=0)
    usual_gap = gap.rolling(USUAL_GAP_DAYS, min_periods=30).mean()
    features["nearby_gap"] = (gap - usual_gap).mean(axis=1)
    return features


# Select training and test periods
def split_by_period(prices, horizon, start, end):
    wait = pd.Timedelta(days=horizon)
    answer_date = prices["arrival_date"] + wait
    train = prices[answer_date < start]
    test = prices[(prices["arrival_date"] >= start) & (answer_date <= end)]
    return train, test


# Trains the model 
def train_model(train, feature_names):
    target = np.log(train["future_price"] / train["modal_price"])
    return LGBMRegressor(**MODEL_SETTINGS).fit(train[feature_names], target)


# Turns Prediction into rupees 
def predict_price(model, prices, feature_names):
    return prices["modal_price"] * np.exp(model.predict(prices[feature_names]))


# Score models and baseline
def compare_models(daily, nearby, horizon, start, end):
    own = build_features(daily, horizon)
    nearby_features = build_nearby_features(daily, nearby)
    prices = (
        add_future_price(daily, horizon)
        .merge(own, left_on="arrival_date", right_index=True)
        .merge(nearby_features, left_on="arrival_date", right_index=True)
    )
    train, test = split_by_period(prices, horizon, start, end)

    feature_sets = {
        "own_prices": list(own.columns),
        "with_nearby": list(own.columns) + list(nearby_features.columns),
    }
    baseline_score = score(test["future_price"], test["modal_price"])
    result = {
        "days_ahead": horizon,
        "forecasts": len(test),
        "baseline": baseline_score["average_error_percent"],
    }
    for name, feature_names in feature_sets.items():
        model = train_model(train, feature_names)
        predicted = predict_price(model, test, feature_names)
        result[name] = score(test["future_price"], predicted)["average_error_percent"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true")
    is_final_test = parser.parse_args().final_test

    start, end = VALIDATION_START, VALIDATION_END
    if is_final_test:
        start, end = TEST_START, TEST_END

    daily = pd.read_csv(CLEAN_FILE, parse_dates=["arrival_date"])
    nearby = load_nearby_prices()
    results = pd.DataFrame(
        [compare_models(daily, nearby, horizon, start, end) for horizon in HORIZONS]
    )
    print(f"Average error in percent, {start} to {end}")
    print(results.round(2).to_string(index=False))


if __name__ == "__main__":
    main()