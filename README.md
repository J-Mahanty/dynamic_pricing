# Dynamic Pricing
Dynamic Pricing agents (TCS COE)

<hr> <hr>

# Cost Model 

We start with one commodity ( Potatoes in West Bengal from 2015 to 2026). 

Using this dataset - https://www.kaggle.com/datasets/khandelwalmanas/daily-commodity-prices-india?select=csv
Save the yearly files, preferably from 2015 to 2026 in ```data\raw\cost\```

To add a new commodity from West Bengal- change the value of state in ```scripts\filter.py```
Can use the same process to create a new state too. 

Only the specific commodity files are uploaded, rest can be created using the filter.py script again. 

<hr>

The data then passes through ```scripts\eda_markets.py``` for Exploratory Data Anylysis to find out what the data currently looks like and updating ```scripts\clean.py``` if required. Otherwise running them in order will be fine.\
Only the rows corressponding to one market are returned\
<br>
Make sure to choose a market that has appropriate data, or in the real scenario the market coressponding to where we purchase from. This data is used to train our first LightGBM model that analyses cost. The ```scripts\clean.py``` file is used to check if the data is good to use. 

<hr>

The data from the years is used up as such - 

2015 - 2023 : Training\
2024 - 2025 : Testing\
2026 : Extra check

<hr> 

For any given data, run ```src\cost_model_baseline.py``` to see the no-model benchmarks.

LightGBM uses the steps - prepare a table, train, predict, check, for each forecast. The data is then used to train this model based on the functionality needed. The first model uses the above data to predict the cost price relating to a commodity. 

<hr>

The model is trained and compared with the baseline for each case.\
The model is then trained on other sellers to help increase the accurracy of the cost prediction.\
It also takes into account the previous years to not learn patterns that do not exist.\
<br>
It predicts the price 1, 7 or 14 days ahead\
For a normal run : ```python src/cost_model.py``` ( upto 2023)
For a final test, run : ```python src/cost_model.py --final-test``` ( Checks using 2024 and 2025)

These are the outputs of the final test on the first commodity (potato in west bengal)

```
Average error in percent, 1 days ahead
      forecasts  baseline  model
2024        341      0.84   0.84
2025        257      0.82   0.82
all         598      0.83   0.83

Average error in percent, 7 days ahead
      forecasts  baseline  model
2024        329      4.04   3.88
2025        247      3.91   3.65
all         576      3.99   3.78

Average error in percent, 14 days ahead
      forecasts  baseline  model
2024        315      5.60   5.31
2025        235      5.53   4.92
all         550      5.57   5.14
```
<hr> <hr>
# Demand Model 

Using this dataset as our sample retailer - https://www.kaggle.com/datasets/yapwh1208/supermarket-sales-data to train another LightGBM Model. Both of these are then used to estimate a better selling price for the next day. 

<hr> <hr>

# Thompson Sampling 

Note : Make sure to delete the models folder if it already exists if you wish to change the models settings and start again\
<br>
The cost model uses actual data to estimate the cost price of the commidity. 

# Temporary 
At the usual price, we sell 100 kg a day. The usual price means cost + 25%, which is what we assume shoppers are used to paying.\
If our price is 1% above that, we sell 2% less. If it's 1% below, we sell 2% more.\
Each day is randomly busier or quieter, by about 15%, because real shops aren't the same every day.

