# Hybrid + Ensemble on one website

The website now runs both decision systems on every transaction:

| System | Models | Features | Test recall | Legit customers flagged | Precision |
|---|---|---|---|---|---|
| Hybrid (Nischal) | Logistic, LightGBM, Isolation Forest, MiniBatch K-Means, 3-of-4 vote | 18 | 77.4% (1,052 / 1,360) | 524 | 66.8% |
| Ensemble (Saul) | Transformer 0.4 + Logistic 0.3 + LightGBM 0.3, log-odds blend | 47 | 83.5% (1,136 / 1,360) | 429 | 72.6% |

Same test set for both: every transaction from 2019-01-01 on (777,339 rows, 1,360 fraud).
"Flagged" means VERIFY or DENY. The sidebar picks which system gives the final decision;
the other system's decision and every individual model are shown next to it.

## Why the numbers differ

Both pipelines read the same `data/transactions_clean.parquet` and use the same time split
(train before 2018, validation 2018, test 2019). The gap comes from:

1. **Features.** The hybrid uses 18 per-transaction and customer fields. The ensemble adds
   card-history features built in `src/Prepare_data/clean_data.py`: time since the card's
   last purchase, purchases and errors in the last 1h / 24h, new merchant / MCC / state for
   this card, amount vs the card's average, and so on. Those carry most of the signal.
2. **Training data.** The hybrid's supervised models train on a random 500k-row sample
   (about 720 fraud cases). The ensemble's models keep all 10,343 training fraud cases plus
   a sample of normal rows.
3. **Leak fix.** `src/Prepare_data/prepare_data.py` recomputes `away_from_usual_state` from
   training data only. The hybrid does not use that column, so this does not affect it.

## Running it

```
pip install -r requirements.txt
python src/Prepare_data/prepare_data.py     # only if data/splits/ is missing
uvicorn backend.main:app --port 8000
streamlit run frontend/app.py
```

Saul's models load from `src/models/` and his thresholds from
`src/results/decision_thresholds.json`. Because they need card history, they score a real
test transaction by id (the simulation does this automatically; the Manual tab has a
"Screen a Real 2019 Transaction" box). The manual form still uses the two anomaly models.

## Changes on this branch

- `backend/advanced.py`: runs the advanced models and ensemble
  live using historical transaction features.
- `backend/main.py`: new endpoints `/predict-combined`, `/predict-by-id`, `/predict-advanced`,
  `/random-test-id`, `/models-status`. Existing endpoints are unchanged.
- `frontend/app.py`: system selector, both systems in the simulation, live and historical
  tables, and the id lookup.
- `models/isolation_forest_payment.joblib`: retrained with the same script and seed under
  scikit-learn 1.10. The old file was saved with 1.9.1 and cannot load in 1.10, which Saul's
  logistic model needs. `results/hybrid_evaluation.json` was regenerated with
  `ML/evaluate_hybrid.py` so the hybrid numbers match the models actually served.
- `requirements.txt`: scikit-learn 1.10.0 and torch.

The `.joblib` / `.pt` files in the repo root are older copies of Saul's models and are not
used by anything; the live ones are in `src/models/`.

## Final Integration Testing

The combined application was tested on Windows using Python 3.13.

- Automated tests: 70 passed, 0 failed, 1 skipped.
- Dependency check: no broken requirements.
- Live transaction simulation: operational.
- Historical performance dashboard: operational.
- Real transaction screening: operational.
- Transformer live inference: operational.

## Known Limitations

- Some saved models were trained using scikit-learn 1.9.1
  and are loaded using version 1.10.0, producing compatibility
  warnings.
- The locally reconstructed dataset does not reproduce the
  original Transformer predictions exactly.
- A comparison of 5,000 transactions produced 99.88%
  decision agreement, with six different decisions.
- Historical performance metrics represent saved evaluation
  results rather than newly calculated live results.
- This application is an academic prototype and is not
  intended for production financial decision-making.