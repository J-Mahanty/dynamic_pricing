import numpy as np
import pandas as pd

from cost_model_baseline import CLEAN_FILE, COMMODITY, TEST_END, TEST_START

KG_PER_QUINTAL = 100
RESULTS_FILE = CLEAN_FILE.parent / f"{COMMODITY}_simulated_sales.csv"

# The markups Thompson sampling can choose from ( 0.10 refers to 10%)
MARKUPS = [0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
FIXED_MARKUP = 0.25  
TRIAL_DAYS = 3  

# Made-up shopper rule, to be replaced by LGBM2
USUAL_KG = 100  
USUAL_MARKUP = 0.25  
PRICE_SENSITIVITY = 2  
DAILY_VARIATION = 0.15  

# Deterministic methods to find a near accurate result (temporary)
RANDOM_SEED = 42  
REPEATS = 100  