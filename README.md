# FraudShield-AI
AI-powered payment card fraud detection using supervised and unsupervised learning

Methods/ algorithms that we will be using to train our model 

For supervised learning we will use:
1) Logistic Regression
2) Random Forest
3) LightGBM or XGboost
Builds trees one after another, with each new tree fixing the mistakes of the ones before it.
Pros:

Usually the most accurate method for table-style data 
Built-in setting for rare classes (scale_pos_weight), no need for SMOTE(creates synthetic data if the minority class is considered too low)
LightGBM is very fast on millions of rows and can use category columns directly
Handles missing values on its own

Cons

More settings to tune (learning rate, tree depth, number of trees)
Can overfit if the settings are wrong, so you need a validation set
A "black box" unless you add an explanation tool like SHAP

Unsupervised Model
1) Isolation Forest

33 numeric features: ['amount', 'has_chip', 'num_cards_issued', 'credit_limit', 'year_pin_last_changed', 'current_age', 'retirement_age', 'latitude', 'longitude', 'per_capita_income', 'yearly_income', 'total_debt', 'credit_score', 'num_credit_cards', 'is_online', 'has_error', 'err_bad_card_number', 'err_bad_cvv', 'err_bad_expiration', 'err_bad_pin', 'err_bad_zipcode', 'err_insufficient_balance', 'err_technical_glitch', 'hour', 'day_of_week', 'month', 'account_age_years', 'years_since_pin_change', 'card_expired', 'is_refund', 'amount_to_limit', 'is_foreign', 'away_from_usual_state']
6 categorical features: ['use_chip', 'merchant_state', 'mcc', 'card_brand', 'card_type', 'gender']

/Users/saulvilla/FraudShield-AI/src/.venv/bin/python /Users/saulvilla/FraudShield-AI/src/prepare_data.py
Loading clean data...
transactions  fraud fraud_rate
date                                
2010        831529   2573     0.309%
2011        863428     37     0.004%
2012        885421    923     0.104%
2013        907304   1337     0.147%
2014        915073    664     0.073%
2015        930224   2189     0.235%
2016        932762   2448     0.262%
2017        937284    172     0.018%
2018        934599   1629     0.174%
2019        777339   1360     0.175%

Splitting by date...
Building train-only features...

split          rows    fraud  fraud rate   date range
train     7,203,025   10,343      0.144%   2010-01-01 to 2017-12-31
val         934,599    1,629      0.174%   2018-01-01 to 2018-12-31
test        777,339    1,360      0.175%   2019-01-01 to 2019-10-31

RAW DATA (Kaggle)
transactions_data.csv, cards_data.csv, users_data.csv,
train_fraud_labels.json, mcc_codes.json
│
▼
┌──────────────────┐
│  clean_data.py   │   ETL: extract, clean, engineer features
└──────────────────┘
│  data/transactions_clean.parquet
│  data/transactions_clean_sample.parquet
▼
┌──────────────────┐
│ prepare_data.py  │   temporal split + feature contract
└──────────────────┘
│  data/splits/train.parquet, val.parquet, test.parquet
│  data/splits/features.json
▼
┌──────────────────┐  imports   ┌──────────────────┐
│ train_logistic.py│──────────▶│  load_split()     │ (from prepare_data.py)
│ (and future      │──────────▶│  evaluate()       │ (from evaluate.py)
│  train_*.py)     │            └──────────────────┘
└──────────────────┘
│  models/logistic.joblib           (trained model)
│  results/metrics_*.json, *.png    (scores + charts)
│  predictions/*.parquet            (per-transaction probabilities)
▼
decision.py → 03_model_comparison.ipynb → simulate.py   (coming next)