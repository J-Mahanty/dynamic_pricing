import json

import numpy as np
import pandas as pd

import cost_model
import demand_model
from cost_model_baseline import CLEAN_FILE, COMMODITY, CONFIG, PROJECT_FOLDER
from demand_model_baseline import CHECK_PERIODS, load_daily_sales, select_period

MARKET = CONFIG["products"][COMMODITY]["market"]
WEB_DATA_FILE = PROJECT_FOLDER / CONFIG["web_data_file"]

# The markups Thompson sampling can choose from (0.45 means 45%))
MARKUPS = [0.45, 0.50, 0.55, 0.60, 0.65]

USUAL_MARKUP = 0.55
MARKUP_RANGE = 0.025
DAYS_AHEAD = 1  


# Loads all cost prices from markets
def load_prices():
    own_daily = pd.read_csv(CLEAN_FILE, parse_dates=["arrival_date"])
    markets = cost_model.load_all_markets()
    return own_daily, markets, cost_model.build_state_prices(markets)


# Loads sales data for all items 
def load_demand():
    all_items = pd.read_csv(demand_model.ALL_ITEMS_FILE, parse_dates=["date"])
    shop_sales = demand_model.measure_shop_sales(all_items)
    own_days = demand_model.prepare_days(load_daily_sales(), shop_sales)
    return own_days, demand_model.prepare_all_items(all_items, shop_sales)


# Forecasts the cost per kg using the cost model 
def forecast_from(model, clues, today_price, evenings):
    rows = clues.loc[evenings].assign(modal_price=today_price.loc[evenings])
    return cost_model.predict_price(model, rows, list(clues.columns)).to_numpy() / cost_model.KG_PER_QUINTAL


# Dealing with missing prices 
def fill_daily_prices(own_daily):
    return own_daily.set_index("arrival_date")["modal_price"].asfreq("D").ffill()


# Trains on all demands using the version that passed the test
def train_demand(all_days):
    clue_names = list(demand_model.build_clues(all_days, all_days["price"]).columns)
    model = demand_model.train_model(all_days, clue_names, demand_model.ALL_ITEMS_SETTINGS)
    return model, clue_names


# Measures what to use the next day to predict 
def prepare_next_day(date, cost, past_costs):
    usual_price = 1 + USUAL_MARKUP
    no_change = ["last_7_days", "yesterday", "same_weekday", "month_sales"]
    no_change += ["shop_yesterday", "shop_week", "shop_month"]
    return pd.DataFrame(
        {
            "date": [date],
            "cost": cost,
            "week_cost": past_costs.tail(7).mean(),
            "week_price": past_costs.tail(7).mean() * usual_price,
            "month_price": past_costs.tail(28).mean() * usual_price,
            **{name: 1.0 for name in no_change},
        }
    )


# Predicts the sales on the markup based on the clues 
def predict_each_markup(model, clue_names, next_day):
    options = {}
    for markup in MARKUPS:
        price = next_day["cost"] * (1 + markup)
        options[markup] = demand_model.predict_sales(model, next_day, price, clue_names).iloc[0]
    return options


# Creates the table for Thompson sampling to choose from
def learn_from_real_sales(own_days, all_days):
    results = []
    for _, start, end in [*CHECK_PERIODS, *demand_model.FINAL_PERIODS]:
        model, clue_names = train_demand(all_days[all_days["date"] < start])
        days = select_period(own_days, start, end)
        predicted = demand_model.predict_sales(model, days, days["price"], clue_names)
        markup = days["price"] / days["cost"] - 1
        results.append(pd.DataFrame({"markup": markup, "ratio": days["kg_sold"] / predicted}))
    results = pd.concat(results)
    return {
        markup: results.loc[(results["markup"] - markup).abs() <= MARKUP_RANGE, "ratio"]
        for markup in MARKUPS
    }
    

# Thompson sampling
def choose_markup(expected_sales, results, random):
    imagined = {}
    for markup, ratios in results.items():
        uncertainty = ratios.std() / np.sqrt(len(ratios))
        correction = ratios.mean() + uncertainty * random.standard_t(len(ratios) - 1)
        imagined[markup] = markup * expected_sales[markup] * correction
    return max(imagined, key=imagined.get)


# NEED TO UPDATE THIS FUNCTION 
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
            "usual_kg": cost_model.USUAL_KG,
            "usual_markup": USUAL_MARKUP,
            "price_sensitivity": cost_model.PRICE_SENSITIVITY,
        },
    }
    WEB_DATA_FILE.parent.mkdir(exist_ok=True)
    WEB_DATA_FILE.write_text(f"window.PRICING = {json.dumps(content)};\n", encoding="utf-8")


# Setting the next day's prices
def set_next_prices():
    own_daily, markets, state = load_prices()
    models = cost_model.get_models(own_daily, markets, state)
    today_price = fill_daily_prices(own_daily)
    today = today_price.index[-1]
    next_date = today + pd.Timedelta(days=DAYS_AHEAD)

    clues = cost_model.build_clues(own_daily, state, DAYS_AHEAD)
    cost = forecast_from(models[DAYS_AHEAD], clues, today_price, [today])[0]

    own_days, all_days = load_demand()
    model, clue_names = train_demand(all_days)
    past_costs = today_price / cost_model.KG_PER_QUINTAL
    next_day = prepare_next_day(next_date, cost, past_costs)
    expected_sales = predict_each_markup(model, clue_names, next_day)

    results = learn_from_real_sales(own_days, all_days)
    random = np.random.default_rng(today.toordinal())
    markup = choose_markup(expected_sales, results, random)

    print(f"Latest cost: {past_costs.iloc[-1]:.2f} per kg on {today:%Y-%m-%d}")
    print(f"Expected cost on {next_date:%Y-%m-%d}: {cost:.2f} per kg")
    print(f"Markup: {markup:.0%}")
    print(f"Price to charge: {cost * (1 + markup):.2f} per kg\n")

    options = pd.DataFrame(
        {
            "markup_percent": [option * 100 for option in MARKUPS],
            "price_per_kg": [cost * (1 + option) for option in MARKUPS],
            "sales_vs_usual_percent": [expected_sales[option] * 100 for option in MARKUPS],
            "real_days": [len(results[option]) for option in MARKUPS],
        }
    )
    print(options.round(2).to_string(index=False))


def main():
    set_next_prices()


if __name__ == "__main__":
    main()
