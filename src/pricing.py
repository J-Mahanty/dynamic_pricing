import argparse  
import json

import numpy as np
import pandas as pd

from cost_model import (
    FINAL_PERIODS,
    HORIZONS,
    KG_PER_QUINTAL,
    build_clues,
    build_state_prices,
    build_table,
    get_models,  
    load_all_markets,
    predict_price,
    train_until,  
)
from cost_model_baseline import CLEAN_FILE, COMMODITY

RESULTS_FILE = CLEAN_FILE.parent / f"{COMMODITY}_simulated_sales.csv"

PROJECT_FOLDER = CLEAN_FILE.parents[2]
CONFIG = {
    "market": "Kalipur",
    "web_data_file": "web/data.js",
}
MARKET = CONFIG["market"]
WEB_DATA_FILE = PROJECT_FOLDER / CONFIG["web_data_file"]

# The markups Thompson sampling can choose from (0.10 means 10%))
MARKUPS = [0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
FIXED_MARKUP = 0.25  # the simple rule we compare against
TRIAL_DAYS = 3  # try every markup this many times before trusting the results

# Made-up shopper rule, to be replaced by LGBM2
USUAL_KG = 100  
USUAL_MARKUP = 0.25  
PRICE_SENSITIVITY = 2  
DAILY_VARIATION = 0.15  

RANDOM_SEED = 42  
REPEATS = 100  
DAYS_TO_SHOW = 5  


# Loads all cost prices from markets
def load_prices():
    own_daily = pd.read_csv(CLEAN_FILE, parse_dates=["arrival_date"])
    markets = load_all_markets()
    return own_daily, markets, build_state_prices(markets)


# Loads past sales. For now these are the simulated ones saved by --replay
def load_sales():
    if not RESULTS_FILE.exists():
        raise SystemExit("No sales yet. Run this first: python src/pricing.py --replay")
    return pd.read_csv(RESULTS_FILE, parse_dates=["date"])



# Forecasts the cost per kg using the cost model 
def forecast_from(model, clues, today_price, evenings):
    rows = clues.loc[evenings].assign(modal_price=today_price.loc[evenings])
    return predict_price(model, rows, list(clues.columns)).to_numpy() / KG_PER_QUINTAL


# Dealing with missing prices 
def fill_daily_prices(own_daily):
    return own_daily.set_index("arrival_date")["modal_price"].asfreq("D").ffill()


# In case of retraining
def forecast_past_costs(own_daily, markets, state, horizon):
    all_tables = pd.concat(
        [build_table(daily, state, horizon)[0] for daily in markets.values()]
    )
    clues = build_clues(own_daily, state, horizon)
    real_price = fill_daily_prices(own_daily)

    costs = []
    for _, start, end in FINAL_PERIODS:
        days = pd.date_range(start, end)
        # The price for each day is decided this many days earlier
        evenings = days - pd.Timedelta(days=horizon)
        model = train_until(all_tables, list(clues.columns), horizon, evenings[0])
        costs.append(
            pd.DataFrame(
                {
                    "forecast_cost": forecast_from(model, clues, real_price, evenings),
                    "real_cost": real_price.loc[days].to_numpy() / KG_PER_QUINTAL,
                },
                index=days,
            )
        )
    return pd.concat(costs)


# SIMULATED will be replaced later
def simulate_sales(price, real_cost, day_luck):
    # How far our price is above or below what shoppers are used to
    usual_price = real_cost * (1 + USUAL_MARKUP)
    price_difference = price / usual_price - 1
    average_kg = USUAL_KG * (1 - PRICE_SENSITIVITY * price_difference)
    return max(average_kg * (1 + DAILY_VARIATION * day_luck), 0)


# Thompson sampling
def choose_markup(results, times_chosen, random):
    if any(len(scores) < TRIAL_DAYS for scores in results.values()):
        return min(MARKUPS, key=times_chosen.get)

    imagined = {}
    for markup, scores in results.items():
        days_tried = len(scores)
        uncertainty = np.std(scores, ddof=1) / np.sqrt(days_tried)

        
        imagined[markup] = np.mean(scores) + uncertainty * random.standard_t(days_tried - 1)
    return max(imagined, key=imagined.get)



def trade_one_day(day, markup, day_luck):
    price = day.forecast_cost * (1 + markup)
    kg_sold = simulate_sales(price, day.real_cost, day_luck)
    return {
        "date": f"{day.Index:%Y-%m-%d}",
        "forecast_cost": day.forecast_cost,
        "real_cost": day.real_cost,
        "markup_percent": markup * 100,
        "price_per_kg": price,
        "kg_sold": kg_sold,
        "profit": (price - day.real_cost) * kg_sold,
    }


# Replays every day with Thompson sampling
def run_thompson(costs, luck, horizon, random):
    results = {markup: [] for markup in MARKUPS}
    times_chosen = {markup: 0 for markup in MARKUPS}
    trades = []
    for number, (day, day_luck) in enumerate(zip(costs.itertuples(), luck)):
        
        if number >= horizon:
            known = trades[number - horizon]
            results[known["markup"]].append(known["profit"] / known["real_cost"])

        markup = choose_markup(results, times_chosen, random)
        times_chosen[markup] += 1
        trades.append({"markup": markup, **trade_one_day(day, markup, day_luck)})
    return pd.DataFrame(trades).drop(columns="markup")


# Uses markup that never changes
def run_fixed(costs, luck, markup):
    return pd.DataFrame(
        [
            trade_one_day(day, markup, day_luck)
            for day, day_luck in zip(costs.itertuples(), luck)
        ]
    )


# Runs both strategies on the same costs
def compare_strategies(costs, horizon, seed):
    random = np.random.default_rng(seed)
    luck = random.standard_normal(len(costs))
    thompson = run_thompson(costs, luck, horizon, random)
    return thompson, run_fixed(costs, luck, FIXED_MARKUP)


# Profit of the Thomposon sampling
def extra_profit_percent(thompson, fixed):
    return (thompson["profit"].sum() / fixed["profit"].sum() - 1) * 100


# The markup Thompson sampling settled on
def favourite_markup(thompson):
    return thompson["markup_percent"].mode()[0]



def summarise(costs, main_run, horizon):
    forecast_error = (costs["forecast_cost"] / costs["real_cost"] - 1).abs().mean() * 100

    # Repeating with different factors
    repeats = [compare_strategies(costs, horizon, seed) for seed in range(REPEATS)]
    gains = [extra_profit_percent(thompson, fixed) for thompson, fixed in repeats]
    daily_profits = [thompson["profit"].mean() for thompson, _ in repeats]
    return {
        "days_ahead": horizon,
        "cost_error_percent": forecast_error,
        "favourite_markup": favourite_markup(main_run),
        "profit_per_day": np.mean(daily_profits),
        "extra_profit_percent": np.mean(gains),
        f"wins_out_of_{REPEATS}": sum(gain > 0 for gain in gains),
    }


# Saves one row per day
def save_all_predictions(trades_by_horizon):
    shared = ["date", "real_cost"]
    first = next(iter(trades_by_horizon.values()))
    tables = [first[shared]]
    for horizon, trades in trades_by_horizon.items():
        tables.append(trades.drop(columns=shared).add_suffix(f"_{horizon}d"))
    pd.concat(tables, axis=1).round(2).to_csv(RESULTS_FILE, index=False)



# Saves the simulated sales, to be replaced later
def replay():
    own_daily, markets, state = load_prices()
    print("Costs are forecast by LightGBM. Sales and profit are SIMULATED.")

    trades_by_horizon, summaries = {}, []
    for horizon in HORIZONS:
        costs = forecast_past_costs(own_daily, markets, state, horizon)
        thompson, _ = compare_strategies(costs, horizon, RANDOM_SEED)
        trades_by_horizon[horizon] = thompson
        summaries.append(summarise(costs, thompson, horizon))

        print(f"\nPrices set {horizon} days ahead, last {DAYS_TO_SHOW} days:")
        print(thompson.tail(DAYS_TO_SHOW).round(2).to_string(index=False))

    print(f"\nSummary, compared with always adding {FIXED_MARKUP:.0%}:")
    print(pd.DataFrame(summaries).round(2).to_string(index=False))

    save_all_predictions(trades_by_horizon)
    print(f"\nEvery day is saved in {RESULTS_FILE.name}")


# Scores of each markup
def learn_from_sales(sales, horizon):
    scores = sales[f"profit_{horizon}d"] / sales["real_cost"]
    used = sales[f"markup_percent_{horizon}d"]
    return {markup: list(scores[used == round(markup * 100, 2)]) for markup in MARKUPS}


def save_for_web(rows, latest_cost, latest_day, sales):
    predictions = []
    for row in rows:
        past_forecast = sales[f"forecast_cost_{row['days_ahead']}d"]
        past_error = (past_forecast / sales["real_cost"] - 1).abs().mean() * 100
        predictions.append({**row, "typical_error_percent": past_error})

    content = {
        "commodity": COMMODITY,
        "market": MARKET,
        "latest_date": f"{latest_day:%Y-%m-%d}",
        "latest_cost": latest_cost,
        "predictions": predictions,
        "history": [
            {"date": f"{day.date:%Y-%m-%d}", "cost": day.real_cost, "price": day.price_per_kg_1d}
            for day in sales.itertuples()
        ],
        "markups": MARKUPS,
        "shopper_rule": {
            "usual_kg": USUAL_KG,
            "usual_markup": USUAL_MARKUP,
            "price_sensitivity": PRICE_SENSITIVITY,
        },
    }
    WEB_DATA_FILE.parent.mkdir(exist_ok=True)
    WEB_DATA_FILE.write_text(f"window.PRICING = {json.dumps(content)};\n", encoding="utf-8")


# Setting the next day's prices
def set_next_prices():
    own_daily, markets, state = load_prices()
    sales = load_sales()
    models = get_models(own_daily, markets, state)
    today_price = fill_daily_prices(own_daily)
    today = today_price.index[-1]

    random = np.random.default_rng(today.toordinal())

    rows = []
    for horizon in HORIZONS:
        clues = build_clues(own_daily, state, horizon)
        cost = forecast_from(models[horizon], clues, today_price, [today])[0]
        results = learn_from_sales(sales, horizon)
        times_chosen = {markup: len(scores) for markup, scores in results.items()}
        markup = choose_markup(results, times_chosen, random)
        rows.append(
            {
                "date": f"{today + pd.Timedelta(days=horizon):%Y-%m-%d}",
                "days_ahead": horizon,
                "forecast_cost": cost,
                "markup_percent": markup * 100,
                "price_per_kg": cost * (1 + markup),
            }
        )

    latest_cost = today_price.iloc[-1] / KG_PER_QUINTAL
    save_for_web(rows, latest_cost, today, sales)

    print(f"Latest cost: {latest_cost:.2f} per kg on {today:%Y-%m-%d}")
    print("Markups were learned from SIMULATED sales.\n")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\nOpen web/index.html to see this as a page")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    if parser.parse_args().replay:
        replay()
    else:
        set_next_prices()


if __name__ == "__main__":
    main()
