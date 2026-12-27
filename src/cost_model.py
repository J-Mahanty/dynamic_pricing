import argparse
import json 

import numpy as np
import pandas as pd
from lightgbm import Booster, LGBMRegressor

from cost_model_baseline import (
    CLEAN_FILE,
    COMMODITY,
    CONFIG,
    PROJECT_FOLDER,
    TEST_END,
    TEST_START,
    add_future_price,
    score,
)

STATE = CONFIG["state"].replace(" ", "_")
MARKET_SUFFIX = " APMC"
ALL_MARKETS_FILE = CLEAN_FILE.parent / f"{COMMODITY}_{STATE}.csv"

HORIZONS = [1, 7, 14]

CHECK_PERIODS = [
    (str(year), f"{year}-01-01", f"{year}-12-31") for year in range(2019, 2024)
]
FINAL_PERIODS = [("2024", TEST_START, "2024-12-31"), ("2025", "2025-01-01", TEST_END)]

LAG_DAYS = [1, 3, 7, 14, 30]
AVERAGE_DAYS = [7, 30, 90]
STATE_CHANGE_DAYS = [3, 7, 14]
USUAL_GAP_DAYS = 90
SEASON_YEARS = [1, 2, 3]
DAYS_IN_YEAR = 365

MIN_DAYS = 730  
MAX_FILL_DAYS = 14  
PUBLISH_DELAY_DAYS = 1  

BLEND_SHARE = 0.5

 
KG_PER_QUINTAL = 100


MODELS_FILE = PROJECT_FOLDER / CONFIG["models_folder"] / f"{COMMODITY}_cost_model.json"
RETRAIN_AFTER_DAYS = 90  
CHECK_DAYS = 45  

MODEL_SETTINGS = {
    "objective": "regression_l1",  
    "n_estimators": 150,  
    "learning_rate": 0.03,  
    "num_leaves": 7,  
    "min_child_samples": 500,  
    "subsample": 0.8,  
    "subsample_freq": 1,
    "colsample_bytree": 0.8,  
    "reg_lambda": 1.0,  
    "random_state": 42,  
    "verbose": -1,
}


# Returns clean daily prices for every market as a table
def load_all_markets():
    prices = pd.read_csv(ALL_MARKETS_FILE, parse_dates=["arrival_date"])

    prices["market"] = prices["market"].str.strip().str.removesuffix(MARKET_SUFFIX)

    is_valid = (prices["min_price"] > 0) & prices["modal_price"].between(
        prices["min_price"], prices["max_price"]
    )
    prices = prices[is_valid]

    main_variety = prices.groupby("market")["variety"].agg(lambda names: names.mode()[0])
    prices = prices[prices["variety"] == prices["market"].map(main_variety)]

    markets = {}
    for market, market_prices in prices.groupby("market"):
        daily = market_prices.groupby("arrival_date")["modal_price"].median().reset_index()
        if len(daily) >= MIN_DAYS:
            markets[market] = daily
    return markets


# Turn prices to logs and then percentages
def daily_log_price(daily):
    return np.log(daily.set_index("arrival_date")["modal_price"].asfreq("D").ffill())


# Works out the average price level and the recent changes across all markets
def build_state_prices(markets):
    log_prices = pd.DataFrame(
        {
            market: np.log(daily.set_index("arrival_date")["modal_price"])
            for market, daily in markets.items()
        }
    )
    filled = log_prices.asfreq("D").ffill(limit=MAX_FILL_DAYS)
    state = pd.DataFrame({"level": filled.mean(axis=1)})
    for days in STATE_CHANGE_DAYS:
        state[f"state_change_{days}d"] = (filled - filled.shift(days)).mean(axis=1)

    return state.shift(PUBLISH_DELAY_DAYS, freq="D")


# Uses the market's own past prices
def build_own_clues(log_price, horizon):
    clues = pd.DataFrame(index=log_price.index)

    for days in LAG_DAYS:
        clues[f"change_{days}d"] = log_price - log_price.shift(days)

    for days in AVERAGE_DAYS:
        clues[f"vs_average_{days}d"] = log_price - log_price.rolling(days).mean()

    clues["volatility_30d"] = log_price.diff().rolling(30).std()

    last_year = log_price.shift(DAYS_IN_YEAR)
    last_year_future = log_price.shift(DAYS_IN_YEAR - horizon)
    clues["vs_last_year"] = log_price - last_year
    clues["change_last_year"] = last_year_future - last_year

    year_position = 2 * np.pi * clues.index.day_of_year / DAYS_IN_YEAR
    clues["season_sin"] = np.sin(year_position)
    clues["season_cos"] = np.cos(year_position)
    return clues


# Compares the markte with the previous sessions 
def build_state_clues(log_price, state, horizon):
    clues = state.reindex(log_price.index)

    gap = log_price - clues.pop("level")
    usual_gap = gap.rolling(USUAL_GAP_DAYS, min_periods=30).mean()
    clues["state_gap"] = gap - usual_gap

    past_changes = [
        log_price.shift(DAYS_IN_YEAR * years - horizon)
        - log_price.shift(DAYS_IN_YEAR * years)
        for years in SEASON_YEARS
    ]
    clues["usual_season_change"] = pd.concat(past_changes, axis=1).mean(axis=1)
    return clues


# Puts all the clues for one market into one table

def build_clues(daily, state, horizon):
    log_price = daily_log_price(daily)
    return pd.concat(
        [
            build_own_clues(log_price, horizon),
            build_state_clues(log_price, state, horizon),
        ],
        axis=1,
    )


# Builds a table of today's price against the predicted 
def build_table(daily, state, horizon):
    clues = build_clues(daily, state, horizon)
    table = add_future_price(daily, horizon).merge(
        clues, left_on="arrival_date", right_index=True
    )
    return table, list(clues.columns)


# Splits into learning and checking 
def split_by_period(table, horizon, start, end):

    answer_date = table["arrival_date"] + pd.Timedelta(days=horizon)
    train = table[answer_date < start]
    test = table[(table["arrival_date"] >= start) & (answer_date <= end)]
    return train, test


# Training the model on how the price changes
def train_model(train, clue_names):
    target = np.log(train["future_price"] / train["modal_price"])
    return LGBMRegressor(**MODEL_SETTINGS).fit(train[clue_names], target)


# Predicts the future price in rupees along with adjustment for errors
def predict_price(model, table, clue_names):
    predicted_change = np.exp(model.predict(table[clue_names])) - 1
    return table["modal_price"] * (1 + BLEND_SHARE * predicted_change)


# Using other markets to learn
def predict_period(own_table, all_tables, clue_names, horizon, period):
    name, start, end = period
    train, _ = split_by_period(all_tables, horizon, start, end)
    _, test = split_by_period(own_table, horizon, start, end)

    model = train_model(train, clue_names)
    return pd.DataFrame(
        {
            "period": name,
            "actual": test["future_price"],
            "baseline": test["modal_price"],  # guess that the price stays the same
            "model": predict_price(model, test, clue_names),
        }
    )


# Average error in percent for the baseline and the model
def score_methods(predictions):
    errors = {
        method: score(predictions["actual"], predictions[method])["average_error_percent"]
        for method in ["baseline", "model"]
    }
    return pd.Series({"forecasts": len(predictions), **errors})


# Runs the whole check for one horizon and returns the results table
def check_horizon(own_daily, markets, state, horizon, periods):
    own_table, clue_names = build_table(own_daily, state, horizon)
    all_tables = pd.concat(
        [build_table(daily, state, horizon)[0] for daily in markets.values()]
    )
    predictions = pd.concat(
        [
            predict_period(own_table, all_tables, clue_names, horizon, period)
            for period in periods
        ]
    )

    results = pd.DataFrame(
        {name: score_methods(rows) for name, rows in predictions.groupby("period")}
    ).T
    results.loc["all"] = score_methods(predictions)
    return results.astype({"forecasts": int})


# Hides every price after the chosen date
def keep_until(daily, date):
    return daily[daily["arrival_date"] <= date]


# Trains on every market up to the latest day
def forecast_price(own_daily, markets, state, horizon):
    today = own_daily.iloc[[-1]]

    
    if horizon == 1:
        return today["modal_price"].iloc[0]

    tables = [build_table(daily, state, horizon) for daily in markets.values()]
    train = pd.concat([table for table, _ in tables])
    clue_names = tables[0][1]

    model = train_model(train, clue_names)
    clues = build_clues(own_daily, state, horizon)
    latest = today.merge(clues, left_on="arrival_date", right_index=True)
    return predict_price(model, latest, clue_names).iloc[0]


# Prints the forecast for every horizon
def print_forecast(own_daily, markets, date):
    past = keep_until(own_daily, date)
    if past.empty:
        raise SystemExit(f"No prices on or before {date:%Y-%m-%d}")

    today = past["arrival_date"].iloc[-1]
    today_price = past["modal_price"].iloc[-1]
    past_markets = {name: keep_until(daily, today) for name, daily in markets.items()}
    past_markets = {name: daily for name, daily in past_markets.items() if len(daily)}
    state = build_state_prices(past_markets)
    real_prices = own_daily.set_index("arrival_date")["modal_price"]

    rows = []
    for horizon in HORIZONS:
        target_date = today + pd.Timedelta(days=horizon)
        price = forecast_price(past, past_markets, state, horizon)
        rows.append(
            {
                "date": f"{target_date:%Y-%m-%d}",
                "days_ahead": horizon,
                "cost_per_kg": price / KG_PER_QUINTAL,
                "change_percent": (price / today_price - 1) * 100,
                "real_cost_per_kg": real_prices.get(target_date, np.nan) / KG_PER_QUINTAL,
            }
        )

    print(f"Latest price: {today_price / KG_PER_QUINTAL:.2f} per kg on {today:%Y-%m-%d}")
    print(pd.DataFrame(rows).round(2).to_string(index=False, na_rep="unknown"))



# Loads the saved models 
def load_saved_models():
    if not MODELS_FILE.exists():
        return {}
    saved = json.loads(MODELS_FILE.read_text())
    return {
        int(horizon): {
            "trained_until": pd.Timestamp(entry["trained_until"]),
            "model": Booster(model_str=entry["model"]),
        }
        for horizon, entry in saved.items()
    }



def save_models(models):
    MODELS_FILE.parent.mkdir(exist_ok=True)
    content = {
        horizon: {
            "trained_until": f"{entry['trained_until']:%Y-%m-%d}",
            "model": entry["model"].model_to_string(),
        }
        for horizon, entry in models.items()
    }
    MODELS_FILE.write_text(json.dumps(content))



# Trains on every market, using only answers known by the last day
def train_until(all_tables, clue_names, horizon, last_day):
    answer_date = all_tables["arrival_date"] + pd.Timedelta(days=horizon)
    return train_model(all_tables[answer_date <= last_day], clue_names).booster_



# Compares the saved model with a newer one
def is_new_model_better(saved_model, own_table, all_tables, clue_names, horizon, latest_day):
    check_start = latest_day - pd.Timedelta(days=CHECK_DAYS)
    recent = own_table[own_table["arrival_date"] >= check_start]
    new_model = train_until(all_tables, clue_names, horizon, check_start)

    old_error, new_error = (
        score(recent["future_price"], predict_price(model, recent, clue_names))[
            "average_error_percent"
        ]
        for model in (saved_model, new_model)
    )
    print(f"{horizon} days ahead: saved model {old_error:.2f}%, new model {new_error:.2f}%")
    return new_error < old_error




# Returns the saved model or retrains if necessary
def get_models(own_daily, markets, state):
    models = load_saved_models()
    latest_day = own_daily["arrival_date"].max()
    has_changed = False

    for horizon in HORIZONS:
        saved = models.get(horizon)
        if saved and (latest_day - saved["trained_until"]).days < RETRAIN_AFTER_DAYS:
            continue

        own_table, clue_names = build_table(own_daily, state, horizon)
        all_tables = pd.concat(
            [build_table(daily, state, horizon)[0] for daily in markets.values()]
        )
        if saved and not is_new_model_better(
            saved["model"], own_table, all_tables, clue_names, horizon, latest_day
        ):
            print(f"{horizon} days ahead: keeping the saved model")
            continue

        # The final model learns from everything, including the days used for checking
        print(f"{horizon} days ahead: training on prices up to {latest_day:%Y-%m-%d}")
        model = train_until(all_tables, clue_names, horizon, latest_day)
        models[horizon] = {"trained_until": latest_day, "model": model}
        has_changed = True

    if has_changed:
        save_models(models)
    return {horizon: models[horizon]["model"] for horizon in HORIZONS}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--forecast", action="store_true")
    parser.add_argument("--date", type=pd.Timestamp)
    options = parser.parse_args()
    periods = FINAL_PERIODS if options.final_test else CHECK_PERIODS

    own_daily = pd.read_csv(CLEAN_FILE, parse_dates=["arrival_date"])
    markets = load_all_markets()

    if options.forecast:
        date = options.date or own_daily["arrival_date"].max()
        print_forecast(own_daily, markets, date)
        return

    state = build_state_prices(markets)
    for horizon in HORIZONS:
        print(f"\nAverage error in percent, {horizon} days ahead")
        results = check_horizon(own_daily, markets, state, horizon, periods)
        print(results.round(2).to_string())


if __name__ == "__main__":
    main()