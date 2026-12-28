# Dynamic Pricing
Dynamic Pricing agents (TCS COE)

This Project uses - 
- Cost Model : LightGBM, trained on real agricultural dataset on wholesale prices, as the retailer's buying cost
- Demand Model : LightGBM, trained on supermarket sales dataset as retailer's demand against price
- Thompson Sampling : Choose a price for the retailer for the next day
For one sample commodity. 

In order to use this model on already trained data : run the steps\
Install the requirements : ```pip install -r requirements.txt```\
To get the next day's price : ```python src/pricing.py```\
To prepare the web page : ```python src/pricing.py --web```\
To open the web page : open ```web/index.html``` in a browser

Step 3 only needs to run once and can be skipped if the existing model is being used. 

For using on a different dataset or for another retailer, the models can be trained on using the steps given below by adding the datasets in the appropriate places. Filtering and Cleaning files may also need to be changed if data is not appropriate. 

**Note** : The current model is trained upto at least end of 2022, so the price prediction on the web page is shown from 1st January 2023.\
Click to go the next day, or skip ahead a few days to see the prediction. 

The project is also expected to learn from more day to day data when used by retailer using frequent inputs of sales data using a database system. 

<hr> <hr>


# Architecture
```
       Buying Cost                          Sales Volume
      data/raw/cost                       data/raw/demand
     Existing dataset                     Existing dataset
          (csv)                                 (csv)
            |                                    |
            v                                    v
        filter.py                         clean_demand.py
       clean_cost.py                      (python scripts)
      (python scripts)                      Developed for
       Developed for                        this dataset 
        this dataset                             |
            |                                    |
            v                                    v
      cost_model.py                       demand_model.py
    LightGBM: next day's               LightGBM: expected sales
        cost per kg                         at each markup
   Microsoft (Open source)             Microsoft (Open Source)
     trained from scratch               trained from scratch
            |                                    |
            +-----------------+------------------+
                              |
                              v
                         pricing.py
              Thompson sampling: picks the markup
                        (python script)
                              |
                 +------------+------------+
                 |                         |
                 v                         v
         Next day's price             web/data.js
          in the terminal         (created by pricing.py)                 
                                           |
                                           v
                                    web/index.html
                                   (uses html, css, js)
```
# Economic Rules Used

**1. Selling Price** : 
```
Selling price = Cost x (1 + Markup)
```

**2. Price elasticity of demand** : 
```
Elasticity = % change in sales / % change in price
```
Note : This is not directly employed by a formula, LGBM for demand model learns this from real data given.

**3. Profit maximisation** : 
```
Gross profit = (Selling price - Cost) x Quantity sold
```
**Factors accounted for in deciding the price for the next day :**
- Buying Cost of the product 
- Variation of buying cost with time 
- Profit Maximizing markup 
- Change in demand with time 
- Change in demand with selling price

<hr> <hr>

# Cost Model 

We start with one commodity.

Using this dataset - https://www.kaggle.com/datasets/khandelwalmanas/daily-commodity-prices-india?select=csv
Save the yearly files, preferably from 2015 to 2026 in ```data\raw\cost\```

To add a new commodity from West Bengal or other states - add it under `products` in ```config.json``` and change the value of state and commodity
Can use the same process to create a new state too. 

Only the specific commodity files are uploaded, rest can be created using the filter.py script again. 

<hr>

Note : To test on new data, model needs to first trained on it, run ```scripts\filter.py``` and then ```scripts\clean_cost.py``` and check for any irregularities.\
The data then passes through ```scripts\eda_markets.py``` for Exploratory Data Anylysis to find out what the data currently looks like and updating ```scripts\clean_cost.py``` if required. Otherwise running them in order will be fine.\
Only the rows corressponding to one market are returned\
<br>
Make sure to choose a market that has appropriate data, or in the real scenario the market coressponding to where we purchase from. This data is used to train our first LightGBM model that analyses cost. The ```scripts\clean_cost.py``` file is used to check if the data is good to use. 

<hr>

The data from the years is used up as such - 

2015 - 2023 : Training\
2024 - 2025 : Testing

<hr> 

For any given data, run ```src\cost_model_baseline.py``` to see the no-model benchmarks.

LightGBM uses the steps - prepare a table, train, predict, check, for each forecast. The data is then used to train this model based on the functionality needed. The first model uses the above data to predict the cost price relating to a commodity. 

<hr>

The model is trained and compared with the baseline for each case.\
The model is then trained on other markets to help increase the accurracy of the cost prediction.\
It also takes into account the previous years to not learn patterns that do not exist.\
<br>
It predicts the price 1, 7 or 14 days ahead\
For a normal run : ```python src/cost_model.py``` ( upto 2023)
For a final test, run : ```python src/cost_model.py --final-test``` ( Checks using 2024 and 2025)

These are the outputs of the test on the first commodity (Potato in West Bengal)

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

The model was then trained on the 2nd commodity, which was ultimately used (Brinjal in West Bengal). These are the outputs of the checks on 2019 to 2023.

```
Average error in percent, 1 days ahead
      forecasts  baseline  model
2019        350      5.91   5.91
2020        333      5.92   5.92
2021        356      3.86   3.86
2022        358      5.05   5.05
2023        308      5.33   5.33
all        1705      5.20   5.20

Average error in percent, 7 days ahead
      forecasts  baseline  model
2019        341     18.22  17.25
2020        325     14.37  14.01
2021        348     10.11  10.55
2022        350     15.76  15.48
2023        303     16.03  15.47
all        1667     14.86  14.53

Average error in percent, 14 days ahead
      forecasts  baseline  model
2019        334     25.33  22.15
2020        317     20.99  19.76
2021        341     14.72  14.98
2022        343     23.76  22.28
2023        296     22.91  21.85
all        1631     21.50  20.16
```

<hr> <hr>

# Demand Model 

Using this dataset as our sample retailer - https://www.kaggle.com/datasets/yapwh1208/supermarket-sales-data to train another LightGBM Model. Both of these are then used to estimate a better selling price for the next day.

The model is also trained on available data on all items.\
It uses ```clean_demand.py``` to clean and curate the data for the model to train on.

The sales data is by yapwh1208, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use only). It was cleaned and combined into daily sales, which are shared under the same licence.

<hr> 

The data is separated as follows

2020 - 2022 : Training\
2023 : Testing

<hr>

Using brinjal as the same commodity (to maintain uniformity with the above model)

```
Demand error in percent for brinjal, one day ahead
              days  baseline  all_items  all_items_shop  average
2023 Jan-Jun   180      36.0      29.69           28.52    28.58
all            180      36.0      29.69           28.52    28.58

Change in sales (percent) if the price had been different:
      all_items  all_items_shop  average
-20%       10.5            11.7      9.8
-10%        3.8             4.6      3.7
+0%         0.0             0.0      0.0
+10%       -4.4            -4.6     -3.6
+20%       -7.5            -7.9     -6.9
```

<hr> <hr>

# Thompson Sampling 

Note : Make sure to delete the models folder if it already exists if you wish to change the models settings and start again
<br>
The cost model uses actual data to estimate the cost price of the commidity. 
Similarly, the demand model estimates how much the retailer would sell at a markup based on the demands seen before.

Thompson sampling then chooses the best option and determines what the selling price should be tomorrow. 
