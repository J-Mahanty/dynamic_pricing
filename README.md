# Dynamic Pricing
Dynamic Pricing agents (TCS COE)

<hr>

We start with one commodity ( Potatoes in West Bengal from 2015 to 2026). 

Using this database - https://www.kaggle.com/datasets/khandelwalmanas/daily-commodity-prices-india?select=csv
Save the yearly files, preferably from 2015 to 2026 in ```data\raw\```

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

