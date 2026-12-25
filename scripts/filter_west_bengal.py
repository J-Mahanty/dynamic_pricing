from pathlib import Path 
import pandas as pd 

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_FOLDER / "data" / "raw"
PROCESSED_FOLDER = PROJECT_FOLDER / "data" / "processed"

YEARS = range(2015, 2027)
STATE = "west bengal"
COMMODITY = "potato"
CHUNK_SIZE = 1_000_000

COLUMNS = [
    "state",
    "district",
    "market",
    "commodity",
    "variety",
    "grade",
    "arrival_date",
    "min_price",
    "max_price",
    "modal_price",
    "commodity_code",
]
