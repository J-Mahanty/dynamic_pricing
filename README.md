# dynamic_pricing
Dynamic Pricing agents (TCS COE)

<hr>

We start with one commodity ( Potatoes in West Bengal from 2015 to 2026). 

Using this database - https://www.kaggle.com/datasets/khandelwalmanas/daily-commodity-prices-india?select=csv
Save the yearly files, preferably from 2015 to 2026 in ```data\raw\```

To add a new commodity from West Bengal- change the value of state in ```scripts\filter.py```
Can use the same process to create a new state too. 

Only the specific commodity files are uploaded, rest can be created using the filter.py script again. 

<hr>

The data then passes through ```scripts\eda_markets.py``` for Explanatory Data Anylysis to find out what the data currently looks like and updating ```scripts\clean.py``` if required. Otherwise running them in order will be fine. 

<hr>

The data from the years is used up as such - 

2015 - 2023 : Training\n 
2024 - 2025 : Testing\n
2026 : Extra check\n

<hr> 
