# FraudShield-AI

AI-powered payment card fraud detection using supervised and unsupervised learning

## Methods

Methods/ algorithms that we will be using to train our model

### Supervised learning

For supervised learning we will use:

1. Logistic Regression
2. Random Forest
3. LightGBM or XGboost

#### LightGBM / XGBoost

Builds trees one after another, with each new tree fixing the mistakes of the ones before it.

**Pros**

- Usually the most accurate method for table-style data
- Built-in setting for rare classes (scale_pos_weight), no need for SMOTE(creates synthetic data if the minority class is considered too low)
- LightGBM is very fast on millions of rows and can use category columns directly
- Handles missing values on its own

**Cons**

- More settings to tune (learning rate, tree depth, number of trees)
- Can overfit if the settings are wrong, so you need a validation set
- A "black box" unless you add an explanation tool like SHAP

### Unsupervised learning

1. Isolation Forest

## Features

**33 numeric features:**

```text
['amount', 'has_chip', 'num_cards_issued', 'credit_limit', 'year_pin_last_changed', 'current_age', 'retirement_age', 'latitude', 'longitude', 'per_capita_income', 'yearly_income', 'total_debt', 'credit_score', 'num_credit_cards', 'is_online', 'has_error', 'err_bad_card_number', 'err_bad_cvv', 'err_bad_expiration', 'err_bad_pin', 'err_bad_zipcode', 'err_insufficient_balance', 'err_technical_glitch', 'hour', 'day_of_week', 'month', 'account_age_years', 'years_since_pin_change', 'card_expired', 'is_refund', 'amount_to_limit', 'is_foreign', 'away_from_usual_state']
```

**6 categorical features:**

```text
['use_chip', 'merchant_state', 'mcc', 'card_brand', 'card_type', 'gender']
```

## Data preparation

```bash
/Users/saulvilla/FraudShield-AI/src/.venv/bin/python /Users/saulvilla/FraudShield-AI/src/prepare_data.py
```

```text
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
```

## Pipeline

```text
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
```

When adding min_frequency to the model it was less accurate. Grouping rare categories made it harder to catch fraud.

## Key

- **ROC-AUC:** How well does the model rank fraud above normal transactions. 0.5 < x < 1.0
- **PR-AUC:** How well does the model find fraud without false alarms across all thresholds. Above Fraud Rate
- **Threshold:** Cut off that determines if a transaction is fruad or not 0.5, 0.0 -> 1.0
- **Precision:** of everything flagged, how much was really fraud 0.7 < x < 1.0
- **F1:** Score that balances recall and precision in one value. only gets high when both values get high. 0.7 < x < 1.0
- **Recall:** Of all real fraud, how much did we catch 0.7 < x < 1.0
- **C:** How closely the model fit the data Highest Pr value
- **Class_Weight:** Exaggerates missed fraud cases over flagged normal transactions. (0: 1, 1: 50) " one missed fraud is worth 50 missed normal transactions"

## Tuning cheat sheet

| I want to… | Change this | File |
|---|---|---|
| Catch more fraud (recall ↑) | Raise class_weight, lower threshold, lower VERIFY_AT | train_logistic.py, evaluate.py |
| Bother fewer real customers (precision ↑) | Lower class_weight, raise threshold, raise VERIFY_AT / DENY_AT | train_logistic.py, evaluate.py |
| Make the model better overall (PR-AUC ↑) | Add behavior features, try C values, try min_frequency | clean_data.py, train_logistic.py |
| Fix overfitting (val much worse than train) | Lower C, use min_frequency | train_logistic.py |
| Make experiments faster | MAX_TRAIN_ROWS = 500_000 | train_logistic.py |
| Keep results from overwriting | Change MODEL_NAME | train_logistic.py |

## Logistic Regression log

### 11/30/2026

**Values:**

- Threshold: 0.5
- C = (0.01, 0.1, 1.0)
- Class_weight: Not made yet
- min_frequency: not made yet

```text
Loading splits...
train: 2,000,000 rows, 2,871 fraud
Training and tuning...
C=0.01   validation PR-AUC = 0.1838
C=0.1    validation PR-AUC = 0.4488
C=1.0    validation PR-AUC = 0.5604
Best C = 1.0

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9856   PR-AUC: 0.5604
At threshold 0.5:  precision 0.021   recall 0.955   F1 0.041
caught fraud (TP): 1,555    missed fraud (FN): 74
false alarms (FP): 72,553    correct normal (TN): 860,417
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     791,336 transactions        68 fraud      791,268 real customers
verify      107,319 transactions        20 fraud      107,299 real customers
deny         35,944 transactions     1,541 fraud       34,403 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9843   PR-AUC: 0.6157
At threshold 0.5:  precision 0.019   recall 0.949   F1 0.037
caught fraud (TP): 1,291    missed fraud (FN): 69
false alarms (FP): 67,504    correct normal (TN): 708,475
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     648,949 transactions        65 fraud      648,884 real customers
verify       95,266 transactions        10 fraud       95,256 real customers
deny         33,124 transactions     1,285 fraud       31,839 real customers
```

```text
Loading splits...
train: 2,000,000 rows, 2,871 fraud
Training and tuning...
C=1.0    validation PR-AUC = 0.5604
C=10.0   validation PR-AUC = 0.5758
C=100.0  validation PR-AUC = 0.6132
Best C = 100.0

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9859   PR-AUC: 0.6132
At threshold 0.5:  precision 0.021   recall 0.955   F1 0.041
caught fraud (TP): 1,555    missed fraud (FN): 74
false alarms (FP): 72,966    correct normal (TN): 860,004
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     791,904 transactions        68 fraud      791,836 real customers
verify      106,341 transactions        18 fraud      106,323 real customers
deny         36,354 transactions     1,543 fraud       34,811 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9847   PR-AUC: 0.6730
At threshold 0.5:  precision 0.019   recall 0.949   F1 0.037
caught fraud (TP): 1,291    missed fraud (FN): 69
false alarms (FP): 67,705    correct normal (TN): 708,274
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     649,338 transactions        65 fraud      649,273 real customers
verify       94,464 transactions        10 fraud       94,454 real customers
deny         33,537 transactions     1,285 fraud       32,252 real customers
```

### 12/01/2026 C = (100.0, 1000.0, 10000.0)

```text
train: 2,000,000 rows, 2,871 fraud
Training and tuning...
C=100.0  validation PR-AUC = 0.6132
C=1000.0 validation PR-AUC = 0.6039
C=10000.0 validation PR-AUC = 0.6071
Best C = 100.0

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9859   PR-AUC: 0.6132
At threshold 0.5:  precision 0.021   recall 0.955   F1 0.041
caught fraud (TP): 1,555    missed fraud (FN): 74
false alarms (FP): 72,966    correct normal (TN): 860,004
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     791,904 transactions        68 fraud      791,836 real customers
verify      106,341 transactions        18 fraud      106,323 real customers
deny         36,354 transactions     1,543 fraud       34,811 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9847   PR-AUC: 0.6730
At threshold 0.5:  precision 0.019   recall 0.949   F1 0.037
caught fraud (TP): 1,291    missed fraud (FN): 69
false alarms (FP): 67,705    correct normal (TN): 708,274
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     649,338 transactions        65 fraud      649,273 real customers
verify       94,464 transactions        10 fraud       94,454 real customers
deny         33,537 transactions     1,285 fraud       32,252 real customers
```

### 12/01/2026 C = (50.0, 100.0, 250.0)

```text
Loading splits...
train: 2,000,000 rows, 2,871 fraud
Training and tuning...
C=50.0   validation PR-AUC = 0.5904
C=100.0  validation PR-AUC = 0.6132
C=250.0  validation PR-AUC = 0.6262
Best C = 250.0

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9837   PR-AUC: 0.6262
At threshold 0.5:  precision 0.021   recall 0.954   F1 0.041
caught fraud (TP): 1,554    missed fraud (FN): 75
false alarms (FP): 71,857    correct normal (TN): 861,113
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     812,599 transactions        70 fraud      812,529 real customers
verify       91,666 transactions        19 fraud       91,647 real customers
deny         30,334 transactions     1,540 fraud       28,794 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9821   PR-AUC: 0.6858
At threshold 0.5:  precision 0.019   recall 0.947   F1 0.037
caught fraud (TP): 1,288    missed fraud (FN): 72
false alarms (FP): 66,802    correct normal (TN): 709,177
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     667,185 transactions        69 fraud      667,116 real customers
verify       82,833 transactions         9 fraud       82,824 real customers
deny         27,321 transactions     1,282 fraud       26,039 real customers
```

### Added min_frequency to logistic_train.py

- min_frequency set to 1000
- C = (0.01, 0.1, 1.0)

```text
train: 1,000,000 rows, 1,392 fraud
normal : fraud = 717 : 1   → 'balanced' makes fraud count ~717x
Training and tuning...
C=0.01   class_weight={0: 1, 1: 10}    validation PR-AUC = 0.0528
C=0.01   class_weight={0: 1, 1: 50}    validation PR-AUC = 0.0582
C=0.01   class_weight=balanced         validation PR-AUC = 0.0689
C=0.1    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.0535
C=0.1    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.0563
C=0.1    class_weight=balanced         validation PR-AUC = 0.0704
C=1.0    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.0520
C=1.0    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.0551
C=1.0    class_weight=balanced         validation PR-AUC = 0.0711
Best C = 1.0, class_weight = balanced

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9536   PR-AUC: 0.0711
At threshold 0.5:  precision 0.018   recall 0.898   F1 0.034
caught fraud (TP): 1,463    missed fraud (FN): 166
false alarms (FP): 81,796    correct normal (TN): 851,174
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     805,413 transactions       122 fraud      805,291 real customers
verify       94,806 transactions        89 fraud       94,717 real customers
deny         34,380 transactions     1,418 fraud       32,962 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9493   PR-AUC: 0.0730
At threshold 0.5:  precision 0.016   recall 0.900   F1 0.032
caught fraud (TP): 1,224    missed fraud (FN): 136
false alarms (FP): 73,198    correct normal (TN): 702,781
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     663,197 transactions        96 fraud      663,101 real customers
verify       83,365 transactions        76 fraud       83,289 real customers
deny         30,777 transactions     1,188 fraud       29,589 real customers
```

### Run at 500,000 max rows

- min_frequency set to 10
- C = (0.01, 0.1, 1.0)

```text
train: 500,000 rows, 690 fraud
normal : fraud = 724 : 1   → 'balanced' makes fraud count ~724x
Training and tuning...
C=0.01   class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1175
C=0.01   class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1455
C=0.01   class_weight=balanced         validation PR-AUC = 0.0682
C=0.1    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.3232
C=0.1    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.2948
C=0.1    class_weight=balanced         validation PR-AUC = 0.1371
C=1.0    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.4474
C=1.0    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.3777
C=1.0    class_weight=balanced         validation PR-AUC = 0.1825
Best C = 1.0, class_weight = {0: 1, 1: 10}

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9863   PR-AUC: 0.4474
At threshold 0.5:  precision 0.617   recall 0.521   F1 0.565
caught fraud (TP): 848    missed fraud (FN): 781
false alarms (FP): 527    correct normal (TN): 932,443
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     932,559 transactions       706 fraud      931,853 real customers
verify        1,284 transactions       372 fraud          912 real customers
deny            756 transactions       551 fraud          205 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9871   PR-AUC: 0.4659
At threshold 0.5:  precision 0.643   recall 0.537   F1 0.585
caught fraud (TP): 730    missed fraud (FN): 630
false alarms (FP): 406    correct normal (TN): 775,573
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     775,623 transactions       554 fraud      775,069 real customers
verify        1,114 transactions       353 fraud          761 real customers
deny            602 transactions       453 fraud          149 real customers
```

### Run at 500,000 max rows

- min_frequency set to 100
- C = (0.01, 0.1, 1.0)

```text
train: 500,000 rows, 690 fraud
normal : fraud = 724 : 1   → 'balanced' makes fraud count ~724x
Training and tuning...
C=0.01   class_weight={0: 1, 1: 10}    validation PR-AUC = 0.0796
C=0.01   class_weight={0: 1, 1: 50}    validation PR-AUC = 0.0976
C=0.01   class_weight=balanced         validation PR-AUC = 0.0832
C=0.1    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1151
C=0.1    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1112
C=0.1    class_weight=balanced         validation PR-AUC = 0.0953
C=1.0    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1383
C=1.0    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1066
C=1.0    class_weight=balanced         validation PR-AUC = 0.0988
Best C = 1.0, class_weight = {0: 1, 1: 10}

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9401   PR-AUC: 0.1383
At threshold 0.5:  precision 0.318   recall 0.195   F1 0.242
caught fraud (TP): 318    missed fraud (FN): 1,311
false alarms (FP): 683    correct normal (TN): 932,287
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     932,865 transactions     1,202 fraud      931,663 real customers
verify        1,314 transactions       299 fraud        1,015 real customers
deny            420 transactions       128 fraud          292 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9407   PR-AUC: 0.1192
At threshold 0.5:  precision 0.299   recall 0.163   F1 0.211
caught fraud (TP): 221    missed fraud (FN): 1,139
false alarms (FP): 517    correct normal (TN): 775,462
Decision buckets (verify >= 0.35, deny >= 0.75):
approve     775,983 transactions     1,030 fraud      774,953 real customers
verify        1,086 transactions       267 fraud          819 real customers
deny            270 transactions        63 fraud          207 real customers
```

### Run at 500,000 max rows

- min_frequency set to 100
- C = (0.01, 0.1, 1.0)
- VERIFY_AT = 0.25
- DENY_AT = 0.65

```text
train: 500,000 rows, 690 fraud
normal : fraud = 724 : 1   → 'balanced' makes fraud count ~724x
Training and tuning...
C=0.01   class_weight={0: 1, 1: 10}    validation PR-AUC = 0.0796
C=0.01   class_weight={0: 1, 1: 50}    validation PR-AUC = 0.0976
C=0.01   class_weight=balanced         validation PR-AUC = 0.0832
C=0.1    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1151
C=0.1    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1112
C=0.1    class_weight=balanced         validation PR-AUC = 0.0953
C=1.0    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1383
C=1.0    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1066
C=1.0    class_weight=balanced         validation PR-AUC = 0.0988
Best C = 1.0, class_weight = {0: 1, 1: 10}

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9401   PR-AUC: 0.1383
At threshold 0.5:  precision 0.318   recall 0.195   F1 0.242
caught fraud (TP): 318    missed fraud (FN): 1,311
false alarms (FP): 683    correct normal (TN): 932,287
Decision buckets (verify >= 0.25, deny >= 0.65):
approve     931,600 transactions     1,064 fraud      930,536 real customers
verify        2,354 transactions       378 fraud        1,976 real customers
deny            645 transactions       187 fraud          458 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9407   PR-AUC: 0.1192
At threshold 0.5:  precision 0.299   recall 0.163   F1 0.211
caught fraud (TP): 221    missed fraud (FN): 1,139
false alarms (FP): 517    correct normal (TN): 775,462
Decision buckets (verify >= 0.25, deny >= 0.65):
approve     774,903 transactions       918 fraud      773,985 real customers
verify        1,979 transactions       334 fraud        1,645 real customers
deny            457 transactions       108 fraud          349 real customers
```

### Run at 500,000 max rows

- min_frequency set to 100
- C = (1.0, 10.0, 100.0)
- VERIFY_AT = 0.25
- DENY_AT = 0.65

```text
train: 500,000 rows, 690 fraud
normal : fraud = 724 : 1   → 'balanced' makes fraud count ~724x
Training and tuning...
C=1.0    class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1383
C=1.0    class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1066
C=1.0    class_weight=balanced         validation PR-AUC = 0.0988
C=10.0   class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1408
C=10.0   class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1037
C=10.0   class_weight=balanced         validation PR-AUC = 0.0994
C=100.0  class_weight={0: 1, 1: 10}    validation PR-AUC = 0.1382
C=100.0  class_weight={0: 1, 1: 50}    validation PR-AUC = 0.1067
C=100.0  class_weight=balanced         validation PR-AUC = 0.0999
Best C = 10.0, class_weight = {0: 1, 1: 10}

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9237   PR-AUC: 0.1408
At threshold 0.5:  precision 0.321   recall 0.190   F1 0.239
caught fraud (TP): 310    missed fraud (FN): 1,319
false alarms (FP): 655    correct normal (TN): 932,315
Decision buckets (verify >= 0.25, deny >= 0.65):
approve     931,668 transactions     1,080 fraud      930,588 real customers
verify        2,300 transactions       359 fraud        1,941 real customers
deny            631 transactions       190 fraud          441 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9254   PR-AUC: 0.1199
At threshold 0.5:  precision 0.300   recall 0.157   F1 0.206
caught fraud (TP): 214    missed fraud (FN): 1,146
false alarms (FP): 499    correct normal (TN): 775,480
Decision buckets (verify >= 0.25, deny >= 0.65):
approve     775,031 transactions       933 fraud      774,098 real customers
verify        1,857 transactions       307 fraud        1,550 real customers
deny            451 transactions       120 fraud          331 real customers
```

### Run at 2,000,000 max rows

- min_frequency set to  None
- C = (250.0)
- VERIFY_AT = 0.25
- DENY_AT = 0.65

```text
train: 2,000,000 rows, 2,871 fraud
normal : fraud = 696 : 1   → 'balanced' makes fraud count ~696x
Training and tuning...
C=250.0  class_weight={0: 1, 1: 10}    validation PR-AUC = 0.5220
C=250.0  class_weight={0: 1, 1: 50}    validation PR-AUC = 0.5860
C=250.0  class_weight=balanced         validation PR-AUC = 0.6262
Best C = 250.0, class_weight = balanced

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9837   PR-AUC: 0.6262
At threshold 0.5:  precision 0.021   recall 0.954   F1 0.041
caught fraud (TP): 1,554    missed fraud (FN): 75
false alarms (FP): 71,857    correct normal (TN): 861,113
Decision buckets (verify >= 0.25, deny >= 0.65):
approve     769,546 transactions        67 fraud      769,479 real customers
verify      122,395 transactions        19 fraud      122,376 real customers
deny         42,658 transactions     1,543 fraud       41,115 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9821   PR-AUC: 0.6858
At threshold 0.5:  precision 0.019   recall 0.947   F1 0.037
caught fraud (TP): 1,288    missed fraud (FN): 72
false alarms (FP): 66,802    correct normal (TN): 709,177
Decision buckets (verify >= 0.25, deny >= 0.65):
approve     630,772 transactions        65 fraud      630,707 real customers
verify      107,174 transactions        11 fraud      107,163 real customers
deny         39,393 transactions     1,284 fraud       38,109 real customers
```

### Run at 2,000,000 max rows

- min_frequency set to  None
- C = (250.0)
- VERIFY_AT = 0.30
- DENY_AT = 0.70

```text
train: 2,000,000 rows, 2,871 fraud
normal : fraud = 696 : 1   → 'balanced' makes fraud count ~696x
Training and tuning...
C=250.0  class_weight={0: 1, 1: 10}    validation PR-AUC = 0.5220
C=250.0  class_weight={0: 1, 1: 50}    validation PR-AUC = 0.5860
C=250.0  class_weight=balanced         validation PR-AUC = 0.6262
Best C = 250.0, class_weight = balanced

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9837   PR-AUC: 0.6262
At threshold 0.5:  precision 0.021   recall 0.954   F1 0.041
caught fraud (TP): 1,554    missed fraud (FN): 75
false alarms (FP): 71,857    correct normal (TN): 861,113
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     792,220 transactions        69 fraud      792,151 real customers
verify      106,719 transactions        19 fraud      106,700 real customers
deny         35,660 transactions     1,541 fraud       34,119 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9821   PR-AUC: 0.6858
At threshold 0.5:  precision 0.019   recall 0.947   F1 0.037
caught fraud (TP): 1,288    missed fraud (FN): 72
false alarms (FP): 66,802    correct normal (TN): 709,177
Decision buckets (verify >= 0.3, deny >= 0.7):
approve     649,934 transactions        68 fraud      649,866 real customers
verify       94,632 transactions        10 fraud       94,622 real customers
deny         32,773 transactions     1,282 fraud       31,491 real customers
```

## What each feature tells the model

| Feature | Fraud pattern it catches |
|---|---|
| seconds_since_last_txn | Stolen cards are often used rapidly, many times in a row |
| card_txn_count_so_far | New cards behave differently from long-used ones |
| amount_minus_card_avg | "This is way more than this person usually spends" |
| amount_above_card_max | Largest purchase this card has ever made |
| new_merchant_for_card / new_mcc_for_card | Never shopped here, or at this type of store, before |
| new_state_for_card | First in-person purchase in this state |
| txns_last_1h / txns_last_24h | Bursts of activity |
| amount_last_24h | Draining the card quickly |
| errors_last_24h | Bad PINs or bad CVVs just before a purchase, i.e. someone guessing |
| online_x_amount, night_x_online | Combinations Logistic Regression can't work out alone |

> **A leak to know about:** away_from_usual_state works out each client's usual state from all of their transactions, including later ones and ones in val/test. That's a small leak of future data. To fix it, compute the usual state from train rows only, or from the card's past rows like your new features do.

### Logistic Regression with the new features

```text
train: 2,000,000 rows, 2,853 fraud
normal : fraud = 700 : 1   → 'balanced' makes fraud count ~700x
Training and tuning...
C=250.0  class_weight=balanced         validation PR-AUC = 0.7249
Best C = 250.0, class_weight = balanced

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9973   PR-AUC: 0.7249
At threshold 0.5:  precision 0.036   recall 0.990   F1 0.069
caught fraud (TP): 1,612    missed fraud (FN): 17
false alarms (FP): 43,711    correct normal (TN): 889,259
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     929,262 transactions       167 fraud      929,095 real customers
verify        4,128 transactions       507 fraud        3,621 real customers
deny          1,209 transactions       955 fraud          254 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9975   PR-AUC: 0.7589
At threshold 0.5:  precision 0.032   recall 0.990   F1 0.062
caught fraud (TP): 1,347    missed fraud (FN): 13
false alarms (FP): 40,523    correct normal (TN): 735,456
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     772,561 transactions       101 fraud      772,460 real customers
verify        3,685 transactions       420 fraud        3,265 real customers
deny          1,093 transactions       839 fraud          254 real customers
```

## Transformer Encoder classifier

- 1st) clustering unsupervised vs supervised equivalent to outerlayers
- Classical data try classical things?

## LightGBM model

### Overfitting settings

| Setting | What it does | Current | Values to try |
|---|---|---|---|
| colsample_bytree | Each tree sees only this share of features | 0.8 | 0.5, 0.7, 0.8, 1.0 |
| subsample | Each tree sees only this share of rows | 0.8 | 0.6, 0.8, 1.0 |
| reg_lambda | Penalty on extreme leaf values (similar to C, but higher = more penalty) | 1.0 | 0, 1, 5, 10 |
| reg_alpha | A different penalty that can switch weak features off | not set | 0, 0.1, 1 |
| max_depth | Hard limit on how many questions deep a tree goes | not set (-1 = unlimited) | -1, 6, 8, 12 |
| min_split_gain | Only split if it improves things by at least this much | not set (0) | 0, 0.01, 0.1 |

### Reading the results

| Signal | Means | Fix |
|---|---|---|
| ROC-AUC < 0.5 | Bug | Check the data |
| PR-AUC ≈ fraud rate | Learned nothing | Check features and labels |
| PR-AUC > 0.95 | Possible leakage | Check the top feature |
| Train ≫ val (gap > 0.15) | Overfitting | Simpler trees / ↓ C |
| Train ≈ val, both low | Underfitting | More complex model / features |
| trees used ≈ max | Not finished | ↑ trees or ↑ learning_rate |
| trees used < 50 | Overfits fast | ↓ learning_rate / simpler trees |
| FN high, PR-AUC good | Threshold | ↓ VERIFY_AT |
| FP high, PR-AUC good | Threshold | ↑ VERIFY_AT / DENY_AT |
| FN and FP high | Model | Features, LightGBM, tuning |
| Missed fraud is one type | Blind spot | Add a feature for that type |
| Winner at the edge of the grid | Range too small | Extend the range |
| Change < 0.01 | Noise | Stop tuning |

### First run

```text
train: 7,203,025 rows, 10,343 fraud
Training and tuning...
{'num_leaves': 31, 'scale_pos_weight': 1, 'min_child_samples': 100}  trees used:   27   validation PR-AUC = 0.7442
{'num_leaves': 31, 'scale_pos_weight': 10, 'min_child_samples': 100}  trees used: 1480   validation PR-AUC = 0.6043
{'num_leaves': 127, 'scale_pos_weight': 1, 'min_child_samples': 100}  trees used:  100   validation PR-AUC = 0.7298
{'num_leaves': 127, 'scale_pos_weight': 10, 'min_child_samples': 100}  trees used:  493   validation PR-AUC = 0.5382
Best: {'num_leaves': 31, 'scale_pos_weight': 1, 'min_child_samples': 100}

Top 10 features:
mcc                       282782.668037
online_x_amount           207295.189144
seconds_since_last_txn    181354.038818
amount_last_24h           110747.387032
new_merchant_for_card     106939.297272
merchant_state             59547.426041
amount                     48809.518894
is_online                  38790.086594
card_txn_count_so_far      33858.930931
hour                       31899.194702

===== lightgbm on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9891   PR-AUC: 0.7442
At threshold 0.5:  precision 0.887   recall 0.361   F1 0.513
caught fraud (TP): 588    missed fraud (FN): 1,041
false alarms (FP): 75    correct normal (TN): 932,895
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     934,575 transactions     1,613 fraud      932,962 real customers
verify           21 transactions        14 fraud            7 real customers
deny              3 transactions         2 fraud            1 real customers

===== lightgbm on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9851   PR-AUC: 0.7159
At threshold 0.5:  precision 0.907   recall 0.321   F1 0.474
caught fraud (TP): 437    missed fraud (FN): 923
false alarms (FP): 45    correct normal (TN): 775,934
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     777,331 transactions     1,360 fraud      775,971 real customers
verify            8 transactions         0 fraud            8 real customers
deny              0 transactions         0 fraud            0 real customers
```

### Tweaked some settings

```text
train: 2,000,000 rows, 2,853 fraud
Training and tuning...
{'num_leaves': 31, 'scale_pos_weight': 1, 'min_child_samples': 200}  trees used:  240   validation PR-AUC = 0.6308
{'num_leaves': 31, 'scale_pos_weight': 10, 'min_child_samples': 200}  trees used:  483   validation PR-AUC = 0.4908
{'num_leaves': 127, 'scale_pos_weight': 1, 'min_child_samples': 200}  trees used:  100   validation PR-AUC = 0.5658
{'num_leaves': 127, 'scale_pos_weight': 10, 'min_child_samples': 200}  trees used:  203   validation PR-AUC = 0.3874
Best: {'num_leaves': 31, 'scale_pos_weight': 1, 'min_child_samples': 200}

Top 10 features:
mcc                      68720.243321
amount_last_24h          57767.660348
online_x_amount          42285.562743
is_online                24385.125634
merchant_state           18170.659024
hour                     17855.704402
new_merchant_for_card    13398.092000
amount                    9517.958253
card_txn_count_so_far     9042.792816
amount_minus_card_avg     5044.236730

===== lightgbm on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9975   PR-AUC: 0.6308
At threshold 0.5:  precision 0.908   recall 0.224   F1 0.359
caught fraud (TP): 365    missed fraud (FN): 1,264
false alarms (FP): 37    correct normal (TN): 932,933
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     934,560 transactions     1,591 fraud      932,969 real customers
verify           33 transactions        32 fraud            1 real customers
deny              6 transactions         6 fraud            0 real customers

===== lightgbm on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9971   PR-AUC: 0.5973
At threshold 0.5:  precision 0.892   recall 0.171   F1 0.286
caught fraud (TP): 232    missed fraud (FN): 1,128
false alarms (FP): 28    correct normal (TN): 775,951
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     777,337 transactions     1,358 fraud      775,979 real customers
verify            2 transactions         2 fraud            0 real customers
deny              0 transactions         0 fraud            0 real customers
```

### Tweaked more settings

```text
train: 2,000,000 rows, 2,853 fraud
Training and tuning...
{'num_leaves': 15, 'scale_pos_weight': 1, 'min_child_samples': 100}  trees used:  309   validation PR-AUC = 0.6433
{'num_leaves': 15, 'scale_pos_weight': 5, 'min_child_samples': 100}  trees used:  676   validation PR-AUC = 0.5793
{'num_leaves': 31, 'scale_pos_weight': 1, 'min_child_samples': 100}  trees used:  288   validation PR-AUC = 0.6695
{'num_leaves': 31, 'scale_pos_weight': 5, 'min_child_samples': 100}  trees used:  303   validation PR-AUC = 0.5420
Best: {'num_leaves': 31, 'scale_pos_weight': 1, 'min_child_samples': 100}

Top 10 features:
mcc                       80750.838662
seconds_since_last_txn    45389.103252
online_x_amount           42560.545630
merchant_state            25397.078036
is_online                 25075.444271
hour                      21160.103926
amount_last_24h           18520.229345
new_merchant_for_card     17511.869227
card_txn_count_so_far     11101.483242
amount                     7047.167734

===== lightgbm on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9978   PR-AUC: 0.6695
At threshold 0.5:  precision 0.918   recall 0.234   F1 0.374
caught fraud (TP): 382    missed fraud (FN): 1,247
false alarms (FP): 34    correct normal (TN): 932,936
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     934,562 transactions     1,592 fraud      932,970 real customers
verify           35 transactions        35 fraud            0 real customers
deny              2 transactions         2 fraud            0 real customers

===== lightgbm on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9974   PR-AUC: 0.6331
At threshold 0.5:  precision 0.906   recall 0.185   F1 0.307
caught fraud (TP): 251    missed fraud (FN): 1,109
false alarms (FP): 26    correct normal (TN): 775,953
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     777,335 transactions     1,356 fraud      775,979 real customers
verify            4 transactions         4 fraud            0 real customers
deny              0 transactions         0 fraud            0 real customers
```

### After suggested tweaks

```text
train: 7,203,025 rows, 10,343 fraud
Training and tuning...
{'num_leaves': 31, 'min_child_samples': 100}  trees used:   28   validation PR-AUC = 0.7279
{'num_leaves': 31, 'min_child_samples': 50}  trees used:   30   validation PR-AUC = 0.7487
{'num_leaves': 31, 'min_child_samples': 20}  trees used:   29   validation PR-AUC = 0.7330
{'num_leaves': 31, 'min_child_samples': 50, 'min_data_per_group': 20, 'cat_smooth': 1}  trees used:  146   validation PR-AUC = 0.7635
Best: {'num_leaves': 31, 'min_child_samples': 50, 'min_data_per_group': 20, 'cat_smooth': 1}

Top 10 features:
mcc                       482023.551482
online_x_amount           212129.948955
amount_last_24h           116054.276509
new_merchant_for_card     114805.762531
seconds_since_last_txn     67471.867296
merchant_state             63473.039171
hour                       38695.513458
amount                     31712.621279
card_txn_count_so_far      26187.251526
is_online                  25830.335114

===== lightgbm on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9934   PR-AUC: 0.7635
At threshold 0.5:  precision 0.928   recall 0.330   F1 0.487
caught fraud (TP): 538    missed fraud (FN): 1,091
false alarms (FP): 42    correct normal (TN): 932,928
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     934,545 transactions     1,578 fraud      932,967 real customers
verify           51 transactions        48 fraud            3 real customers
deny              3 transactions         3 fraud            0 real customers

===== lightgbm on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9890   PR-AUC: 0.7362
At threshold 0.5:  precision 0.944   recall 0.284   F1 0.436
caught fraud (TP): 386    missed fraud (FN): 974
false alarms (FP): 23    correct normal (TN): 775,956
Decision buckets (verify >= 0.98, deny >= 0.9999):
approve     777,328 transactions     1,350 fraud      775,978 real customers
verify           11 transactions        10 fraud            1 real customers
deny              0 transactions         0 fraud            0 real customers
```
```text
Loading splits...
train: 7,203,025 rows, 10,343 fraud
Training and tuning...
{'num_leaves': 31, 'min_child_samples': 50, 'min_data_per_group': 20, 'cat_smooth': 1}  trees used:  146   validation PR-AUC = 0.7635
Best: {'num_leaves': 31, 'min_child_samples': 50, 'min_data_per_group': 20, 'cat_smooth': 1}

Top 10 features:
mcc                       482023.551482
online_x_amount           212129.948955
amount_last_24h           116054.276509
new_merchant_for_card     114805.762531
seconds_since_last_txn     67471.867296
merchant_state             63473.039171
hour                       38695.513458
amount                     31712.621279
card_txn_count_so_far      26187.251526
is_online                  25830.335114

Saved model to models\lightgbm.joblib
Score it with: python evaluate_models.py lightgbm
```

## Logistic Regression at full scale (~30 mins)

```text
train: 7,203,025 rows, 10,343 fraud
normal : fraud = 695 : 1   → 'balanced' makes fraud count ~695x
Training and tuning...
C=250.0  class_weight=balanced         validation PR-AUC = 0.6886
Best C = 250.0, class_weight = balanced

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9980   PR-AUC: 0.6886
At threshold 0.5:  precision 0.037   recall 0.999   F1 0.072
caught fraud (TP): 1,627    missed fraud (FN): 2
false alarms (FP): 42,186    correct normal (TN): 890,784
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     613,840 transactions         0 fraud      613,840 real customers
verify      276,946 transactions         2 fraud      276,944 real customers
deny         43,813 transactions     1,627 fraud       42,186 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9983   PR-AUC: 0.7092
At threshold 0.5:  precision 0.034   recall 0.998   F1 0.065
caught fraud (TP): 1,357    missed fraud (FN): 3
false alarms (FP): 39,058    correct normal (TN): 736,921
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     483,487 transactions         0 fraud      483,487 real customers
verify      253,437 transactions         3 fraud      253,434 real customers
deny         40,415 transactions     1,357 fraud       39,058 real customers
```

## Isolation Forest

```text
Loading splits...
fitting on 1,000,000 training rows, 41 numeric features
Training (no labels) and tuning...
{'max_samples': 256}  validation PR-AUC = 0.0142
{'max_samples': 1024}  validation PR-AUC = 0.0300
{'max_samples': 4096}  validation PR-AUC = 0.0365
Best: {'max_samples': 4096}

===== isolation_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9629   PR-AUC: 0.0365
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,629    missed fraud (FN): 0
false alarms (FP): 452,266    correct normal (TN): 480,704
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      20,184 transactions         0 fraud       20,184 real customers
verify      460,520 transactions         0 fraud      460,520 real customers
deny        453,895 transactions     1,629 fraud      452,266 real customers

val:
most unusual   1% of transactions contain  26.6% of all fraud
most unusual   5% of transactions contain  70.2% of all fraud
most unusual  10% of transactions contain  97.5% of all fraud

===== isolation_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9670   PR-AUC: 0.0392
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,360    missed fraud (FN): 0
false alarms (FP): 370,769    correct normal (TN): 405,210
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      18,651 transactions         0 fraud       18,651 real customers
verify      386,559 transactions         0 fraud      386,559 real customers
deny        372,129 transactions     1,360 fraud      370,769 real customers

test:
most unusual   1% of transactions contain  27.7% of all fraud
most unusual   5% of transactions contain  71.4% of all fraud
most unusual  10% of transactions contain  99.8% of all fraud
```

## K-means Clustering

```text
fitting on 1,000,000 training rows, 41 numeric features
Clustering (no labels) and tuning K...
K=10   validation PR-AUC = 0.0461
K=20   validation PR-AUC = 0.0576
K=50   validation PR-AUC = 0.0214
Best K = 20

Riskiest clusters (overall fraud rate 0.145%):
transactions  fraud_rate      amount  is_online    hour  is_foreign  new_merchant_for_card  txns_last_24h
cluster
7                6905       0.035  485.605988      0.728  13.708       0.000                  0.423          1.136
18              21002       0.014   98.258003      0.104  12.995       0.005                  1.000          0.908
2               46283       0.007   46.012001      1.000  12.981       0.000                  0.045          1.910
3                9592       0.007   61.887001      1.000   2.430       0.000                  0.115          1.345
17              16882       0.006   62.294998      0.080  12.815       0.001                  0.049          3.549

===== kmeans on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9810   PR-AUC: 0.0576
At threshold 0.5:  precision 0.004   recall 0.998   F1 0.007
caught fraud (TP): 1,625    missed fraud (FN): 4
false alarms (FP): 451,566    correct normal (TN): 481,404
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      20,141 transactions         0 fraud       20,141 real customers
verify      461,267 transactions         4 fraud      461,263 real customers
deny        453,191 transactions     1,625 fraud      451,566 real customers

===== kmeans on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9879   PR-AUC: 0.0611
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,360    missed fraud (FN): 0
false alarms (FP): 369,301    correct normal (TN): 406,678
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      17,934 transactions         0 fraud       17,934 real customers
verify      388,744 transactions         0 fraud      388,744 real customers
deny        370,661 transactions     1,360 fraud      369,301 real customers
```

```text
Loading splits...
fitting on 1,000,000 training rows, 41 numeric features
Clustering (no labels) and tuning K...
K=10   validation PR-AUC = 0.0461
K=20   validation PR-AUC = 0.0576
K=50   validation PR-AUC = 0.0214
Best K = 20

Riskiest clusters (overall fraud rate 0.145%):
transactions  fraud_rate      amount  is_online    hour  is_foreign  new_merchant_for_card  txns_last_24h
cluster
7                6905       0.035  485.605988      0.728  13.708       0.000                  0.423          1.136
18              21002       0.014   98.258003      0.104  12.995       0.005                  1.000          0.908
2               46283       0.007   46.012001      1.000  12.981       0.000                  0.045          1.910
3                9592       0.007   61.887001      1.000   2.430       0.000                  0.115          1.345
17              16882       0.006   62.294998      0.080  12.815       0.001                  0.049          3.549

===== kmeans on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9810   PR-AUC: 0.0576
At threshold 0.5:  precision 0.004   recall 0.998   F1 0.007
caught fraud (TP): 1,625    missed fraud (FN): 4
false alarms (FP): 451,566    correct normal (TN): 481,404
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      20,141 transactions         0 fraud       20,141 real customers
verify      461,267 transactions         4 fraud      461,263 real customers
deny        453,191 transactions     1,625 fraud      451,566 real customers

===== kmeans on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9879   PR-AUC: 0.0611
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,360    missed fraud (FN): 0
false alarms (FP): 369,301    correct normal (TN): 406,678
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      17,934 transactions         0 fraud       17,934 real customers
verify      388,744 transactions         0 fraud      388,744 real customers
deny        370,661 transactions     1,360 fraud      369,301 real customers
```

## Transformer

```text
train subset: 1,510,343 rows, 10,343 fraud (normal : fraud = 145 : 1)
Preparing features...
47 numeric + 6 categorical tokens + 1 [CLS]
Training and tuning...
settings: BASE_PARAMS
epoch  1  train loss 0.0238  val PR-AUC 0.6594  (342s)
epoch  2  train loss 0.0090  val PR-AUC 0.7620  (399s)
epoch  3  train loss 0.0077  val PR-AUC 0.5895  (6411s)
epoch  4  train loss 0.0072  val PR-AUC 0.7045  (420s)
epoch  5  train loss 0.0068  val PR-AUC 0.4689  (372s)
-> best epoch 2, validation PR-AUC = 0.7620

Best: {'d_model': 32, 'n_layers': 2, 'n_heads': 4, 'ff_mult': 2, 'dropout': 0.1, 'learning_rate': 0.001, 'weight_decay': 1e-05, 'batch_size': 2048, 'epochs': 15, 'patience': 3, 'pos_weight': 1.0}

===== transformer on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9993   PR-AUC: 0.7620
At threshold 0.5:  precision 0.832   recall 0.516   F1 0.637
caught fraud (TP): 841    missed fraud (FN): 788
false alarms (FP): 170    correct normal (TN): 932,800
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     925,476 transactions        18 fraud      925,458 real customers
verify        8,112 transactions       770 fraud        7,342 real customers
deny          1,011 transactions       841 fraud          170 real customers

===== transformer on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9993   PR-AUC: 0.7779
At threshold 0.5:  precision 0.848   recall 0.513   F1 0.639
caught fraud (TP): 698    missed fraud (FN): 662
false alarms (FP): 125    correct normal (TN): 775,854
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     769,699 transactions        17 fraud      769,682 real customers
verify        6,817 transactions       645 fraud        6,172 real customers
deny            823 transactions       698 fraud          125 real customers
```
### Final Tweak
```text
device: mps
Loading splits...
train subset: 510,343 rows, 10,343 fraud (normal : fraud = 48 : 1)
Preparing features...
47 numeric + 6 categorical tokens + 1 [CLS]
Training and tuning...
    epoch  1  train loss 0.0609  val PR-AUC 0.1817  (202s)
    epoch  2  train loss 0.0247  val PR-AUC 0.5161  (183s)
    epoch  3  train loss 0.0194  val PR-AUC 0.7712  (161s)
    epoch  4  train loss 0.0174  val PR-AUC 0.6014  (196s)
    epoch  5  train loss 0.0163  val PR-AUC 0.6424  (216s)
    epoch  6  train loss 0.0155  val PR-AUC 0.5844  (208s)
  -> best epoch 3, validation PR-AUC = 0.7712

Saved model to models/transformer.pt (+ _preprocessor.joblib)

===== transformer on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9991   PR-AUC: 0.7712
At threshold 0.5:  precision 0.480   recall 0.905   F1 0.627
  caught fraud (TP): 1,474    missed fraud (FN): 155
  false alarms (FP): 1,596    correct normal (TN): 931,374
Decision buckets (verify >= 0.02, deny >= 0.5):
  approve     902,514 transactions         1 fraud      902,513 real customers
  verify       29,015 transactions       154 fraud       28,861 real customers
  deny          3,070 transactions     1,474 fraud        1,596 real customers

===== transformer on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9992   PR-AUC: 0.7532
At threshold 0.5:  precision 0.482   recall 0.911   F1 0.631
  caught fraud (TP): 1,239    missed fraud (FN): 121
  false alarms (FP): 1,330    correct normal (TN): 774,649
Decision buckets (verify >= 0.02, deny >= 0.5):
  approve     750,600 transactions         2 fraud      750,598 real customers
  verify       24,170 transactions       119 fraud       24,051 real customers
  deny          2,569 transactions     1,239 fraud        1,330 real customers
```
```text
device: cpu
Loading splits...
train subset: 2,010,343 rows, 10,343 fraud (normal : fraud = 193 : 1)
Preparing features...
47 numeric + 6 categorical tokens + 1 [CLS]
Training and tuning...
    epoch  1  train loss 0.0183  val PR-AUC 0.6651  (1408s)
    epoch  2  train loss 0.0074  val PR-AUC 0.6478  (1713s)
    epoch  3  train loss 0.0065  val PR-AUC 0.6254  (1912s)
    epoch  4  train loss 0.0059  val PR-AUC 0.8243  (1546s)
    epoch  5  train loss 0.0057  val PR-AUC 0.5908  (1356s)
    epoch  6  train loss 0.0055  val PR-AUC 0.4892  (1280s)
    epoch  7  train loss 0.0054  val PR-AUC 0.3611  (1276s)
  -> best epoch 4, validation PR-AUC = 0.8243

Saved model to models\transformer.pt (+ _preprocessor.joblib)

===== transformer on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9986   PR-AUC: 0.8243
At threshold 0.5:  precision 0.610   recall 0.866   F1 0.716
  caught fraud (TP): 1,411    missed fraud (FN): 218
  false alarms (FP): 902    correct normal (TN): 932,068
Decision buckets (verify >= 0.75, deny >= 0.9):
  approve     932,921 transactions       339 fraud      932,582 real customers
  verify          409 transactions       189 fraud          220 real customers
  deny          1,269 transactions     1,101 fraud          168 real customers

===== transformer on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9987   PR-AUC: 0.8366
At threshold 0.5:  precision 0.591   recall 0.878   F1 0.707
  caught fraud (TP): 1,194    missed fraud (FN): 166
  false alarms (FP): 825    correct normal (TN): 775,154
Decision buckets (verify >= 0.75, deny >= 0.9):
  approve     775,938 transactions       281 fraud      775,657 real customers
  verify          384 transactions       193 fraud          191 real customers
  deny          1,017 transactions       886 fraud          131 real customers
```
## Random Forest

### min_samples_leaf = 1

```text
train: 2,000,000 rows, 2,853 fraud
Training and tuning...
{'min_samples_leaf': 1}  train PR-AUC = 0.9607   validation PR-AUC = 0.1039   (6.1 min)
{'min_samples_leaf': 1, 'max_features': 0.3}  train PR-AUC = 0.9457   validation PR-AUC = 0.1723   (4.0 min)
{'min_samples_leaf': 1, 'max_features': 0.5}  train PR-AUC = 0.9393   validation PR-AUC = 0.1896   (5.6 min)
Best: {'min_samples_leaf': 1, 'max_features': 0.5}

Top 10 features:
is_online                0.306239
new_merchant_for_card    0.168090
online_x_amount          0.155391
mcc                      0.071107
merchant_state           0.041876
amount                   0.023560
amount_minus_card_avg    0.021818
amount_last_24h          0.020489
hour                     0.019073
use_chip                 0.019072

===== random_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9772   PR-AUC: 0.1896
At threshold 0.5:  precision 0.846   recall 0.007   F1 0.013
caught fraud (TP): 11    missed fraud (FN): 1,618
false alarms (FP): 2    correct normal (TN): 932,968
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     929,180 transactions       603 fraud      928,577 real customers
verify        5,406 transactions     1,015 fraud        4,391 real customers
deny             13 transactions        11 fraud            2 real customers

===== random_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9426   PR-AUC: 0.1210
At threshold 0.5:  precision 0.000   recall 0.000   F1 0.000
caught fraud (TP): 0    missed fraud (FN): 1,360
false alarms (FP): 0    correct normal (TN): 775,979
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     773,548 transactions       728 fraud      772,820 real customers
verify        3,791 transactions       632 fraud        3,159 real customers
deny              0 transactions         0 fraud            0 real customers
```

### min_samples_leaf = 5

```text
train: 2,000,000 rows, 2,853 fraud
Training and tuning...
{'min_samples_leaf': 5}  train PR-AUC = 0.8095   validation PR-AUC = 0.0872   (2.1 min)
{'min_samples_leaf': 5, 'max_features': 0.3}  train PR-AUC = 0.8221   validation PR-AUC = 0.1622   (4.6 min)
{'min_samples_leaf': 5, 'max_features': 0.5}  train PR-AUC = 0.8241   validation PR-AUC = 0.1713   (5.5 min)
Best: {'min_samples_leaf': 5, 'max_features': 0.5}

Top 10 features:
is_online                0.301361
new_merchant_for_card    0.167296
online_x_amount          0.158723
mcc                      0.070819
merchant_state           0.041745
amount                   0.023107
use_chip                 0.022522
amount_minus_card_avg    0.021020
amount_last_24h          0.020652
hour                     0.019574

===== random_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9907   PR-AUC: 0.1713
At threshold 0.5:  precision 0.440   recall 0.014   F1 0.026
caught fraud (TP): 22    missed fraud (FN): 1,607
false alarms (FP): 28    correct normal (TN): 932,942
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     921,550 transactions       209 fraud      921,341 real customers
verify       12,999 transactions     1,398 fraud       11,601 real customers
deny             50 transactions        22 fraud           28 real customers

===== random_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9841   PR-AUC: 0.1198
At threshold 0.5:  precision 0.000   recall 0.000   F1 0.000
caught fraud (TP): 0    missed fraud (FN): 1,360
false alarms (FP): 17    correct normal (TN): 775,962
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     767,402 transactions       304 fraud      767,098 real customers
verify        9,920 transactions     1,056 fraud        8,864 real customers
deny             17 transactions         0 fraud           17 real customers
```
### evaluate models file (incomplete missing transformer) 
```text
Loading val + test...

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9973   PR-AUC: 0.7249
At threshold 0.5:  precision 0.036   recall 0.990   F1 0.069
caught fraud (TP): 1,612    missed fraud (FN): 17
false alarms (FP): 43,711    correct normal (TN): 889,259
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     646,596 transactions         0 fraud      646,596 real customers
verify      242,680 transactions        17 fraud      242,663 real customers
deny         45,323 transactions     1,612 fraud       43,711 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9975   PR-AUC: 0.7589
At threshold 0.5:  precision 0.032   recall 0.990   F1 0.062
caught fraud (TP): 1,347    missed fraud (FN): 13
false alarms (FP): 40,523    correct normal (TN): 735,456
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     516,472 transactions         0 fraud      516,472 real customers
verify      218,997 transactions        13 fraud      218,984 real customers
deny         41,870 transactions     1,347 fraud       40,523 real customers

===== lightgbm on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9934   PR-AUC: 0.7635
At threshold 0.5:  precision 0.928   recall 0.330   F1 0.487
caught fraud (TP): 538    missed fraud (FN): 1,091
false alarms (FP): 42    correct normal (TN): 932,928
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     931,137 transactions       202 fraud      930,935 real customers
verify        2,882 transactions       889 fraud        1,993 real customers
deny            580 transactions       538 fraud           42 real customers

===== lightgbm on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9890   PR-AUC: 0.7362
At threshold 0.5:  precision 0.944   recall 0.284   F1 0.436
caught fraud (TP): 386    missed fraud (FN): 974
false alarms (FP): 23    correct normal (TN): 775,956
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     774,746 transactions       224 fraud      774,522 real customers
verify        2,184 transactions       750 fraud        1,434 real customers
deny            409 transactions       386 fraud           23 real customers

===== random_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9980   PR-AUC: 0.4680
At threshold 0.5:  precision 0.578   recall 0.016   F1 0.031
caught fraud (TP): 26    missed fraud (FN): 1,603
false alarms (FP): 19    correct normal (TN): 932,951
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     924,137 transactions        18 fraud      924,119 real customers
verify       10,417 transactions     1,585 fraud        8,832 real customers
deny             45 transactions        26 fraud           19 real customers

===== random_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9987   PR-AUC: 0.4279
At threshold 0.5:  precision 0.000   recall 0.000   F1 0.000
caught fraud (TP): 0    missed fraud (FN): 1,360
false alarms (FP): 3    correct normal (TN): 775,976
Decision buckets (verify >= 0.02, deny >= 0.5):
approve     768,428 transactions         0 fraud      768,428 real customers
verify        8,908 transactions     1,360 fraud        7,548 real customers
deny              3 transactions         0 fraud            3 real customers

===== kmeans on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9168   PR-AUC: 0.0237
At threshold 0.5:  precision 0.004   recall 0.996   F1 0.007
caught fraud (TP): 1,623    missed fraud (FN): 6
false alarms (FP): 451,143    correct normal (TN): 481,827
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      19,596 transactions         0 fraud       19,596 real customers
verify      462,237 transactions         6 fraud      462,231 real customers
deny        452,766 transactions     1,623 fraud      451,143 real customers

===== kmeans on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9188   PR-AUC: 0.0247
At threshold 0.5:  precision 0.004   recall 0.995   F1 0.007
caught fraud (TP): 1,353    missed fraud (FN): 7
false alarms (FP): 369,544    correct normal (TN): 406,435
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      16,660 transactions         0 fraud       16,660 real customers
verify      389,782 transactions         7 fraud      389,775 real customers
deny        370,897 transactions     1,353 fraud      369,544 real customers

===== isolation_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9659   PR-AUC: 0.0381
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,629    missed fraud (FN): 0
false alarms (FP): 452,420    correct normal (TN): 480,550
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      20,090 transactions         0 fraud       20,090 real customers
verify      460,460 transactions         0 fraud      460,460 real customers
deny        454,049 transactions     1,629 fraud      452,420 real customers
most unusual   1% of transactions contain  27.4% of all fraud
most unusual   5% of transactions contain  72.1% of all fraud
most unusual  10% of transactions contain  97.8% of all fraud

===== isolation_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9705   PR-AUC: 0.0416
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,360    missed fraud (FN): 0
false alarms (FP): 372,472    correct normal (TN): 403,507
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      18,627 transactions         0 fraud       18,627 real customers
verify      384,880 transactions         0 fraud      384,880 real customers
deny        373,832 transactions     1,360 fraud      372,472 real customers
most unusual   1% of transactions contain  29.4% of all fraud
most unusual   5% of transactions contain  74.5% of all fraud
most unusual  10% of transactions contain  99.9% of all fraud

===== lof on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.6247   PR-AUC: 0.0228
At threshold 0.5:  precision 0.002   recall 0.663   F1 0.004
caught fraud (TP): 1,080    missed fraud (FN): 549
false alarms (FP): 545,677    correct normal (TN): 387,293
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      13,303 transactions        38 fraud       13,265 real customers
verify      374,539 transactions       511 fraud      374,028 real customers
deny        546,757 transactions     1,080 fraud      545,677 real customers
most unusual   1% of transactions contain  23.3% of all fraud
most unusual   5% of transactions contain  34.9% of all fraud
most unusual  10% of transactions contain  39.8% of all fraud

===== lof on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.6264   PR-AUC: 0.0214
At threshold 0.5:  precision 0.002   recall 0.651   F1 0.004
caught fraud (TP): 886    missed fraud (FN): 474
false alarms (FP): 445,995    correct normal (TN): 329,984
Decision buckets (verify >= 0.02, deny >= 0.5):
approve      11,981 transactions        24 fraud       11,957 real customers
verify      318,477 transactions       450 fraud      318,027 real customers
deny        446,881 transactions       886 fraud      445,995 real customers
most unusual   1% of transactions contain  24.4% of all fraud
most unusual   5% of transactions contain  34.9% of all fraud
most unusual  10% of transactions contain  39.9% of all fraud
```

### complete Evalute models 
```text
Loading val + test...

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9971   PR-AUC: 0.7224
At threshold 0.5:  precision 0.036   recall 0.987   F1 0.069
caught fraud (TP): 1,608    missed fraud (FN): 21
false alarms (FP): 43,268    correct normal (TN): 889,702
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     908,747 transactions        60 fraud      908,687 real customers
verify       12,258 transactions        45 fraud       12,213 real customers
deny         13,594 transactions     1,524 fraud       12,070 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9973   PR-AUC: 0.7553
At threshold 0.5:  precision 0.032   recall 0.988   F1 0.063
caught fraud (TP): 1,344    missed fraud (FN): 16
false alarms (FP): 40,015    correct normal (TN): 735,964
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     753,336 transactions        43 fraud      753,293 real customers
verify       11,114 transactions        27 fraud       11,087 real customers
deny         12,889 transactions     1,290 fraud       11,599 real customers

===== lightgbm on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9934   PR-AUC: 0.7635
At threshold 0.5:  precision 0.928   recall 0.330   F1 0.487
caught fraud (TP): 538    missed fraud (FN): 1,091
false alarms (FP): 42    correct normal (TN): 932,928
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     934,293 transactions     1,337 fraud      932,956 real customers
verify          160 transactions       152 fraud            8 real customers
deny            146 transactions       140 fraud            6 real customers

===== lightgbm on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9890   PR-AUC: 0.7362
At threshold 0.5:  precision 0.944   recall 0.284   F1 0.436
caught fraud (TP): 386    missed fraud (FN): 974
false alarms (FP): 23    correct normal (TN): 775,956
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     777,138 transactions     1,168 fraud      775,970 real customers
verify          140 transactions       132 fraud            8 real customers
deny             61 transactions        60 fraud            1 real customers

===== random_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9980   PR-AUC: 0.4671
At threshold 0.5:  precision 0.600   recall 0.017   F1 0.032
caught fraud (TP): 27    missed fraud (FN): 1,602
false alarms (FP): 18    correct normal (TN): 932,952
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     934,584 transactions     1,614 fraud      932,970 real customers
verify           14 transactions        14 fraud            0 real customers
deny              1 transactions         1 fraud            0 real customers

===== random_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9987   PR-AUC: 0.4271
At threshold 0.5:  precision 0.000   recall 0.000   F1 0.000
caught fraud (TP): 0    missed fraud (FN): 1,360
false alarms (FP): 4    correct normal (TN): 775,975
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     777,339 transactions     1,360 fraud      775,979 real customers
verify            0 transactions         0 fraud            0 real customers
deny              0 transactions         0 fraud            0 real customers

===== kmeans on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9168   PR-AUC: 0.0237
At threshold 0.5:  precision 0.004   recall 0.996   F1 0.007
caught fraud (TP): 1,623    missed fraud (FN): 6
false alarms (FP): 451,143    correct normal (TN): 481,827
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     714,349 transactions       134 fraud      714,215 real customers
verify      137,320 transactions       462 fraud      136,858 real customers
deny         82,930 transactions     1,033 fraud       81,897 real customers

===== kmeans on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9188   PR-AUC: 0.0247
At threshold 0.5:  precision 0.004   recall 0.995   F1 0.007
caught fraud (TP): 1,353    missed fraud (FN): 7
false alarms (FP): 369,544    correct normal (TN): 406,435
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     597,353 transactions       114 fraud      597,239 real customers
verify      111,775 transactions       389 fraud      111,386 real customers
deny         68,211 transactions       857 fraud       67,354 real customers

===== isolation_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9659   PR-AUC: 0.0381
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,629    missed fraud (FN): 0
false alarms (FP): 452,420    correct normal (TN): 480,550
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     719,853 transactions        13 fraud      719,840 real customers
verify      134,495 transactions        43 fraud      134,452 real customers
deny         80,251 transactions     1,573 fraud       78,678 real customers
most unusual   1% of transactions contain  27.4% of all fraud
most unusual   5% of transactions contain  72.1% of all fraud
most unusual  10% of transactions contain  97.8% of all fraud

===== isolation_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9705   PR-AUC: 0.0416
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
caught fraud (TP): 1,360    missed fraud (FN): 0
false alarms (FP): 372,472    correct normal (TN): 403,507
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     601,959 transactions         0 fraud      601,959 real customers
verify      109,037 transactions         8 fraud      109,029 real customers
deny         66,343 transactions     1,352 fraud       64,991 real customers
most unusual   1% of transactions contain  29.4% of all fraud
most unusual   5% of transactions contain  74.5% of all fraud
most unusual  10% of transactions contain  99.9% of all fraud

===== lof on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.6247   PR-AUC: 0.0228
At threshold 0.5:  precision 0.002   recall 0.663   F1 0.004
caught fraud (TP): 1,080    missed fraud (FN): 549
false alarms (FP): 545,677    correct normal (TN): 387,293
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     638,744 transactions       780 fraud      637,964 real customers
verify      166,998 transactions       152 fraud      166,846 real customers
deny        128,857 transactions       697 fraud      128,160 real customers
most unusual   1% of transactions contain  23.3% of all fraud
most unusual   5% of transactions contain  34.9% of all fraud
most unusual  10% of transactions contain  39.8% of all fraud

===== lof on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.6264   PR-AUC: 0.0214
At threshold 0.5:  precision 0.002   recall 0.651   F1 0.004
caught fraud (TP): 886    missed fraud (FN): 474
false alarms (FP): 445,995    correct normal (TN): 329,984
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     536,226 transactions       647 fraud      535,579 real customers
verify      137,519 transactions       138 fraud      137,381 real customers
deny        103,594 transactions       575 fraud      103,019 real customers
most unusual   1% of transactions contain  24.4% of all fraud
most unusual   5% of transactions contain  34.9% of all fraud
most unusual  10% of transactions contain  39.9% of all fraud

===== transformer on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9986   PR-AUC: 0.8243
At threshold 0.5:  precision 0.610   recall 0.866   F1 0.716
caught fraud (TP): 1,411    missed fraud (FN): 218
false alarms (FP): 902    correct normal (TN): 932,068
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     932,921 transactions       339 fraud      932,582 real customers
verify          409 transactions       189 fraud          220 real customers
deny          1,269 transactions     1,101 fraud          168 real customers

===== transformer on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9987   PR-AUC: 0.8366
At threshold 0.5:  precision 0.591   recall 0.878   F1 0.707
caught fraud (TP): 1,194    missed fraud (FN): 166
false alarms (FP): 825    correct normal (TN): 775,154
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     775,938 transactions       281 fraud      775,657 real customers
verify          384 transactions       193 fraud          191 real customers
deny          1,017 transactions       886 fraud          131 real customers
```


### Conclusion Final runs for all models
## ensemble model
```text
weights (transformer / logistic / lightgbm)   val PR-AUC   real customers bothered
   0.4 / 0.4 / 0.2            0.8579          660
   0.5 / 0.3 / 0.2            0.8576          622
   0.5 / 0.4 / 0.1            0.8572          615
   0.4 / 0.5 / 0.1            0.8564          630
   0.6 / 0.3 / 0.1            0.8548          605
   0.3 / 0.5 / 0.2            0.8545          702
   0.6 / 0.2 / 0.2            0.8544          626
   0.4 / 0.3 / 0.3            0.8528          730
   0.5 / 0.2 / 0.3            0.8518          679
   0.3 / 0.6 / 0.1            0.8507          720
   alone: transformer        0.8243          742
   alone: lightgbm           0.7635        1,564
   alone: logistic           0.7219        2,115
Chosen weights (by pr_auc): {'transformer': 0.4, 'logistic': 0.4, 'lightgbm': 0.2}


===== ensemble on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9993   PR-AUC: 0.8579
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.008
  caught fraud (TP): 1,629    missed fraud (FN): 0
  false alarms (FP): 402,016    correct normal (TN): 530,954
Comparable across models:  real customers flagged to catch 85% of fraud: 660   fraud caught at >= 90% precision: 65.6%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     851,402 transactions         0 fraud      851,402 real customers
  verify       53,734 transactions         2 fraud       53,732 real customers
  deny         29,463 transactions     1,627 fraud       27,836 real customers

===== ensemble on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9991   PR-AUC: 0.8662
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.008
  caught fraud (TP): 1,360    missed fraud (FN): 0
  false alarms (FP): 342,177    correct normal (TN): 433,802
Comparable across models:  real customers flagged to catch 85% of fraud: 424   fraud caught at >= 90% precision: 68.2%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     707,039 transactions         0 fraud      707,039 real customers
  verify       45,541 transactions         7 fraud       45,534 real customers
  deny         24,759 transactions     1,353 fraud       23,406 real customers
```
## LightGbm Model
```text
Loading splits...
train: 7,203,025 rows, 10,343 fraud
Training and tuning...
  {'num_leaves': 31, 'min_child_samples': 50, 'min_data_per_group': 20, 'cat_smooth': 1}  trees used:  553   validation PR-AUC = 0.7775
Best: {'num_leaves': 31, 'min_child_samples': 50, 'min_data_per_group': 20, 'cat_smooth': 1}

Top 10 features:
mcc                       498458.196810
online_x_amount           216628.022561
amount_last_24h           119615.781391
new_merchant_for_card     117278.865776
seconds_since_last_txn     71310.515831
merchant_state             70618.164930
hour                       43510.846375
amount                     36263.109038
card_txn_count_so_far      33165.701554
is_online                  26479.675841
```
## LOF Model
```text
Loading Splits
fitting on 50,000 training rows, 41 numeric features
Fitting (no labels) and tuning K...
  K=20   validation PR-AUC = 0.0320
  K=50   validation PR-AUC = 0.0099
  K=100  validation PR-AUC = 0.0080
  K=200  validation PR-AUC = 0.0036
Best K = 20
```
## Logistic Regression
```text
Loading splits...
train: 2,010,343 rows, 10,343 fraud (all of it)
normal : fraud = 193 : 1   -> 'balanced' makes fraud count ~193x
Training and tuning...
  alpha=0.004    class_weight=balanced         validation PR-AUC = 0.6903
Best alpha = 0.004, class_weight = balanced
```
## Random Forest 
```text
Loading splits...
train: 1,510,343 rows, 10,343 fraud (all of it)
Training and tuning...
  {'min_samples_leaf': 5, 'max_features': 0.5, 'class_weight': None}  train PR-AUC = 0.9479   validation PR-AUC = 0.5303   (6.4 min)
  {'min_samples_leaf': 20, 'max_features': 0.5, 'class_weight': None}  train PR-AUC = 0.8748   validation PR-AUC = 0.5952   (6.4 min)
Best: {'min_samples_leaf': 20, 'max_features': 0.5, 'class_weight': None}

Top 10 features:
mcc                       0.360116
amount_last_24h           0.103720
online_x_amount           0.074630
merchant_state            0.069347
new_merchant_for_card     0.061217
seconds_since_last_txn    0.055495
hour                      0.029640
amount_to_limit           0.027915
new_mcc_for_card          0.027253
card_txn_count_so_far     0.023406

```
## Isolation Forest
```text
Loading splits...
fitting on 2,000,000 training rows, 41 numeric features
Training (no labels) and tuning...
  {'max_samples': 256}  validation PR-AUC = 0.0234
  {'max_samples': 1024}  validation PR-AUC = 0.0319
  {'max_samples': 4096}  validation PR-AUC = 0.0381
Best: {'max_samples': 4096}
```
## Transformer
```text
===== transformer on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9986   PR-AUC: 0.8243
At threshold 0.5:  precision 0.610   recall 0.866   F1 0.716
caught fraud (TP): 1,411    missed fraud (FN): 218
false alarms (FP): 902    correct normal (TN): 932,068
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     932,921 transactions       339 fraud      932,582 real customers
verify          409 transactions       189 fraud          220 real customers
deny          1,269 transactions     1,101 fraud          168 real customers

===== transformer on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9987   PR-AUC: 0.8366
At threshold 0.5:  precision 0.591   recall 0.878   F1 0.707
caught fraud (TP): 1,194    missed fraud (FN): 166
false alarms (FP): 825    correct normal (TN): 775,154
Decision buckets (verify >= 0.75, deny >= 0.9):
approve     775,938 transactions       281 fraud      775,657 real customers
verify          384 transactions       193 fraud          191 real customers
deny          1,017 transactions       886 fraud          131 real customers
```
## Clustering K-Means
```text
fitting on 500,000 training rows, 41 numeric features
Clustering (no labels) and tuning K...
  K=10   validation PR-AUC = 0.0076
  K=20   validation PR-AUC = 0.0131
  K=50   validation PR-AUC = 0.0237
Best K = 50

Riskiest clusters (overall fraud rate 0.143%):
         transactions  fraud_rate      amount  is_online    hour  is_foreign  new_merchant_for_card  txns_last_24h
cluster                                                                                                           
16                350       0.066  951.560974      0.760  13.640       0.000                  0.694          1.183
34               5956       0.025  185.167999      1.000  13.819       0.000                  0.276          1.062
5                9328       0.014   81.011002      0.106  12.952       0.000                  1.000          0.907
36               2986       0.012   48.662998      0.140  12.835       0.000                  0.073          4.304
47               1582       0.011  265.238007      0.124  12.901       0.013                  0.733          0.905
```
### Evalute All models
```text
Loading val + test...

===== logistic on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9980   PR-AUC: 0.6903
At threshold 0.5:  precision 0.037   recall 0.999   F1 0.071
  caught fraud (TP): 1,627    missed fraud (FN): 2
  false alarms (FP): 42,279    correct normal (TN): 890,691
Comparable across models:  real customers flagged to catch 85% of fraud: 2,470   fraud caught at >= 90% precision: 40.9%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     909,428 transactions        25 fraud      909,403 real customers
  verify       11,978 transactions        41 fraud       11,937 real customers
  deny         13,193 transactions     1,563 fraud       11,630 real customers

===== logistic on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9983   PR-AUC: 0.7094
At threshold 0.5:  precision 0.033   recall 0.999   F1 0.065
  caught fraud (TP): 1,358    missed fraud (FN): 2
  false alarms (FP): 39,226    correct normal (TN): 736,753
Comparable across models:  real customers flagged to catch 85% of fraud: 1,545   fraud caught at >= 90% precision: 41.8%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     753,904 transactions        10 fraud      753,894 real customers
  verify       10,759 transactions        35 fraud       10,724 real customers
  deny         12,676 transactions     1,315 fraud       11,361 real customers

===== lightgbm on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9953   PR-AUC: 0.7775
At threshold 0.5:  precision 0.952   recall 0.332   F1 0.492
  caught fraud (TP): 541    missed fraud (FN): 1,088
  false alarms (FP): 27    correct normal (TN): 932,943
Comparable across models:  real customers flagged to catch 85% of fraud: 1,529   fraud caught at >= 90% precision: 55.3%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     934,277 transactions     1,318 fraud      932,959 real customers
  verify          149 transactions       143 fraud            6 real customers
  deny            173 transactions       168 fraud            5 real customers

===== lightgbm on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9893   PR-AUC: 0.7321
At threshold 0.5:  precision 0.957   recall 0.232   F1 0.373
  caught fraud (TP): 315    missed fraud (FN): 1,045
  false alarms (FP): 14    correct normal (TN): 775,965
Comparable across models:  real customers flagged to catch 85% of fraud: 2,337   fraud caught at >= 90% precision: 49.6%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     777,190 transactions     1,218 fraud      775,972 real customers
  verify           85 transactions        80 fraud            5 real customers
  deny             64 transactions        62 fraud            2 real customers

===== random_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9990   PR-AUC: 0.5952
At threshold 0.5:  precision 0.636   recall 0.291   F1 0.399
  caught fraud (TP): 474    missed fraud (FN): 1,155
  false alarms (FP): 271    correct normal (TN): 932,699
Comparable across models:  real customers flagged to catch 85% of fraud: 1,536   fraud caught at >= 90% precision: 1.2%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     934,476 transactions     1,528 fraud      932,948 real customers
  verify          109 transactions        87 fraud           22 real customers
  deny             14 transactions        14 fraud            0 real customers

===== random_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9990   PR-AUC: 0.4835
At threshold 0.5:  precision 0.458   recall 0.129   F1 0.201
  caught fraud (TP): 175    missed fraud (FN): 1,185
  false alarms (FP): 207    correct normal (TN): 775,772
Comparable across models:  real customers flagged to catch 85% of fraud: 1,404   fraud caught at >= 90% precision: 0.0%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     777,334 transactions     1,360 fraud      775,974 real customers
  verify            5 transactions         0 fraud            5 real customers
  deny              0 transactions         0 fraud            0 real customers

===== kmeans on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9168   PR-AUC: 0.0237
At threshold 0.5:  precision 0.004   recall 0.996   F1 0.007
  caught fraud (TP): 1,623    missed fraud (FN): 6
  false alarms (FP): 451,143    correct normal (TN): 481,827
Comparable across models:  real customers flagged to catch 85% of fraud: 166,638   fraud caught at >= 90% precision: 0.0%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     714,349 transactions       134 fraud      714,215 real customers
  verify      137,320 transactions       462 fraud      136,858 real customers
  deny         82,930 transactions     1,033 fraud       81,897 real customers

===== kmeans on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9188   PR-AUC: 0.0247
At threshold 0.5:  precision 0.004   recall 0.995   F1 0.007
  caught fraud (TP): 1,353    missed fraud (FN): 7
  false alarms (FP): 369,544    correct normal (TN): 406,435
Comparable across models:  real customers flagged to catch 85% of fraud: 139,019   fraud caught at >= 90% precision: 0.1%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     597,353 transactions       114 fraud      597,239 real customers
  verify      111,775 transactions       389 fraud      111,386 real customers
  deny         68,211 transactions       857 fraud       67,354 real customers

===== isolation_forest on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9671   PR-AUC: 0.0381
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
  caught fraud (TP): 1,629    missed fraud (FN): 0
  false alarms (FP): 453,079    correct normal (TN): 479,891
Comparable across models:  real customers flagged to catch 85% of fraud: 54,517   fraud caught at >= 90% precision: 0.0%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     719,968 transactions        12 fraud      719,956 real customers
  verify      135,719 transactions        69 fraud      135,650 real customers
  deny         78,912 transactions     1,548 fraud       77,364 real customers
  most unusual   1% of transactions contain  27.9% of all fraud
  most unusual   5% of transactions contain  77.4% of all fraud
  most unusual  10% of transactions contain  97.9% of all fraud

===== isolation_forest on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9706   PR-AUC: 0.0414
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.007
  caught fraud (TP): 1,360    missed fraud (FN): 0
  false alarms (FP): 371,833    correct normal (TN): 404,146
Comparable across models:  real customers flagged to catch 85% of fraud: 44,881   fraud caught at >= 90% precision: 0.1%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     602,925 transactions         0 fraud      602,925 real customers
  verify      109,257 transactions        33 fraud      109,224 real customers
  deny         65,157 transactions     1,327 fraud       63,830 real customers
  most unusual   1% of transactions contain  29.3% of all fraud
  most unusual   5% of transactions contain  78.6% of all fraud
  most unusual  10% of transactions contain  99.9% of all fraud

===== lof on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.5949   PR-AUC: 0.0251
At threshold 0.5:  precision 0.002   recall 0.595   F1 0.004
  caught fraud (TP): 970    missed fraud (FN): 659
  false alarms (FP): 504,454    correct normal (TN): 428,516
Comparable across models:  real customers flagged to catch 85% of fraud: 848,795   fraud caught at >= 90% precision: 0.0%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     670,344 transactions       842 fraud      669,502 real customers
  verify      152,574 transactions       133 fraud      152,441 real customers
  deny        111,681 transactions       654 fraud      111,027 real customers
  most unusual   1% of transactions contain  26.8% of all fraud
  most unusual   5% of transactions contain  35.7% of all fraud
  most unusual  10% of transactions contain  38.6% of all fraud

===== lof on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.5854   PR-AUC: 0.0243
At threshold 0.5:  precision 0.002   recall 0.575   F1 0.004
  caught fraud (TP): 782    missed fraud (FN): 578
  false alarms (FP): 411,704    correct normal (TN): 364,275
Comparable across models:  real customers flagged to catch 85% of fraud: 711,078   fraud caught at >= 90% precision: 0.1%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     563,222 transactions       713 fraud      562,509 real customers
  verify      124,570 transactions       105 fraud      124,465 real customers
  deny         89,547 transactions       542 fraud       89,005 real customers
  most unusual   1% of transactions contain  26.4% of all fraud
  most unusual   5% of transactions contain  34.7% of all fraud
  most unusual  10% of transactions contain  39.0% of all fraud

===== transformer on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9986   PR-AUC: 0.8243
At threshold 0.5:  precision 0.610   recall 0.866   F1 0.716
  caught fraud (TP): 1,411    missed fraud (FN): 218
  false alarms (FP): 902    correct normal (TN): 932,068
Comparable across models:  real customers flagged to catch 85% of fraud: 742   fraud caught at >= 90% precision: 58.6%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     932,921 transactions       339 fraud      932,582 real customers
  verify          409 transactions       189 fraud          220 real customers
  deny          1,269 transactions     1,101 fraud          168 real customers

===== transformer on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9987   PR-AUC: 0.8366
At threshold 0.5:  precision 0.591   recall 0.878   F1 0.707
  caught fraud (TP): 1,194    missed fraud (FN): 166
  false alarms (FP): 825    correct normal (TN): 775,154
Comparable across models:  real customers flagged to catch 85% of fraud: 555   fraud caught at >= 90% precision: 56.8%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     775,938 transactions       281 fraud      775,657 real customers
  verify          384 transactions       193 fraud          191 real customers
  deny          1,017 transactions       886 fraud          131 real customers

===== ensemble (blend of saved predictions) =====
weights (transformer / logistic / lightgbm)   val PR-AUC   real customers bothered
   0.4 / 0.3 / 0.3            0.8632          621
   0.4 / 0.4 / 0.2            0.8623          658
   0.5 / 0.3 / 0.2            0.8621          587
   0.5 / 0.2 / 0.3            0.8616          578
   0.3 / 0.4 / 0.3            0.8608          684
   0.4 / 0.2 / 0.4            0.8593          663
   0.6 / 0.2 / 0.2            0.8587          579
   0.3 / 0.3 / 0.4            0.8582          694
   0.3 / 0.5 / 0.2            0.8575          720
   0.6 / 0.1 / 0.3            0.8574          610
   alone: transformer        0.8243          742
   alone: lightgbm           0.7775        1,529
   alone: logistic           0.6903        2,470
Chosen weights (by pr_auc): {'transformer': 0.4, 'logistic': 0.3, 'lightgbm': 0.3}


===== ensemble on val =====
rows: 934,599   fraud cases: 1,629
ROC-AUC: 0.9993   PR-AUC: 0.8632
At threshold 0.5:  precision 0.004   recall 1.000   F1 0.009
  caught fraud (TP): 1,629    missed fraud (FN): 0
  false alarms (FP): 375,873    correct normal (TN): 557,097
Comparable across models:  real customers flagged to catch 85% of fraud: 621   fraud caught at >= 90% precision: 66.9%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     851,509 transactions         0 fraud      851,509 real customers
  verify       53,550 transactions         2 fraud       53,548 real customers
  deny         29,540 transactions     1,627 fraud       27,913 real customers

===== ensemble on test =====
rows: 777,339   fraud cases: 1,360
ROC-AUC: 0.9991   PR-AUC: 0.8598
At threshold 0.5:  precision 0.005   recall 1.000   F1 0.009
  caught fraud (TP): 1,360    missed fraud (FN): 0
  false alarms (FP): 297,075    correct normal (TN): 478,904
Comparable across models:  real customers flagged to catch 85% of fraud: 496   fraud caught at >= 90% precision: 67.6%
Decision buckets (fixed verify >= 0.75, deny >= 0.9; NOT comparable across models, real thresholds come from decision.py):
  approve     710,202 transactions         0 fraud      710,202 real customers
  verify       43,235 transactions         6 fraud       43,229 real customers
  deny         23,902 transactions     1,354 fraud       22,548 real customers

Saved models\ensemble.joblib
Next: python decision.py
```
### decision Py 
```text
Goals: deny >= 90% fraud | stop >= 85% of fraud

===== VAL (thresholds chosen here) =====
model               verify_at    deny_at  fraud stopped  fraud approved  real verified  real denied  deny = fraud
ensemble               0.9895     0.9954         85.0%             244            500          121         90.0%
transformer            0.5636     0.9436         85.0%             244            636          106         90.0%
lightgbm              0.01597     0.1956         85.0%             244          1,429          100         90.0%
random_forest           0.257     0.8652         85.0%             244          1,534            2         90.9%
logistic               0.9896          1         85.0%             244          2,396           74         90.0%
isolation_forest       0.9288       none         85.0%             244         54,517            0             -
kmeans                 0.8058       none         85.0%             244        166,641            0             -
lof                    0.1092       none         85.0%             244        848,798            0             -

===== TEST (same thresholds, honest check) =====
model               verify_at    deny_at  fraud stopped  fraud approved  real verified  real denied  deny = fraud
ensemble               0.9895     0.9954         83.5%             224            353           76         91.9%
transformer            0.5636     0.9436         86.6%             182            596           75         90.8%
lightgbm              0.01597     0.1956         78.1%             298            859           48         92.6%
random_forest           0.257     0.8652         80.9%             260          1,215            0             -
logistic               0.9896          1         89.6%             141          2,028           91         87.5%
isolation_forest       0.9288       none         85.1%             203         45,051            0             -
kmeans                 0.8058       none         84.5%             211        135,962            0             -
lof                    0.1092       none         83.2%             228        701,771            0             -

===== PLAIN ENGLISH (test year 2019) =====
Accuracy = % of all transactions handled correctly. Approving EVERYTHING already scores 99.83%,
so compare models on the other columns.

model               accuracy  fraud caught  alerts that are fraud   real customers bothered
ensemble              99.92%           84%                    73%                1 in 1,809
transformer           99.89%           87%                    64%                1 in 1,156
lightgbm              99.84%           78%                    54%                  1 in 856
random_forest         99.81%           81%                    48%                  1 in 639
logistic              99.71%           90%                    37%                  1 in 366
isolation_forest      94.18%           85%                     3%                   1 in 17
kmeans                82.48%           84%                     1%                    1 in 6
lof                    9.69%           83%                     0%                    1 in 1

Fewest real customers bothered on validation: ensemble (621 bothered while stopping 85.0% of fraud)
```