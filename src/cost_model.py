import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from cost_model_baseline import (
    CLEAN_FILE,
    HORIZONS,
    TEST_START,
    add_future_price,
    score,
    select_test_period,
)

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

# Prepares the table - Adjusts for the fact that Dec 31 and Jan 1 are one day apart not 1 year
def build_features(daily, horizon):
    price = daily.set_index("arrival_date")["modal_price"].asfreq("D").ffill()
    log_price = np.log(price)
    features = pd.DataFrame(index=price.index)

    for days in LAG_DAYS:
        features[f"change_{days}d"] = log_price - log_price.shift(days)

    for days in AVERAGE_DAYS:
        features[f"vs_average_{days}d"] = log_price - log_price.rolling(days).mean()

    features["volatility_30d"] = log_price.diff().rolling(30).std()

    last_year = log_price.shift(DAYS_IN_YEAR)
    last_year_future = log_price.shift(DAYS_IN_YEAR - horizon)
    features["vs_last_year"] = log_price - last_year
    features["change_last_year"] = last_year_future - last_year

    year_position = 2 * np.pi * features.index.dayofyear / DAYS_IN_YEAR
    features["season_sin"] = np.sin(year_position)
    features["season_cos"] = np.cos(year_position)
    return features

# Choosing the rows to learn from 
def select_training_period(prices, horizon):
    last_forecast_date = pd.Timestamp(TEST_START) - pd.Timedelta(days=horizon + 1)
    return prices[prices["arrival_date"] <= last_forecast_date]

# Trains the model 
def train_model(train, feature_names):
    target = np.log(train["future_price"] / train["modal_price"])
    return LGBMRegressor(**MODEL_SETTINGS).fit(train[feature_names], target)

# Turns Prediction into rupees 
def predict_price(model, prices, feature_names):
    return prices["modal_price"] * np.exp(model.predict(prices[feature_names]))