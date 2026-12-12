# FraudShield AI

Intelligent Payment Card Fraud Detection and Transaction Decision System

## Project Overview

FraudShield AI is a machine learning application that detects potentially fraudulent payment card transactions and provides three transaction decisions:

- **APPROVE:** Transaction is considered low risk.
- **VERIFY:** Transaction requires additional verification.
- **DENY:** Transaction is considered high risk.

The application combines supervised learning, unsupervised learning, and deep learning to compare two fraud detection systems.

## Detection Systems

### Hybrid System

- Logistic Regression
- LightGBM
- Isolation Forest
- MiniBatch K-Means
- Majority voting (3 out of 4 models)

### Ensemble System

- Transformer
- Logistic Regression
- LightGBM
- Weighted log-odds combination

Random Forest, Isolation Forest, and K-Means are also available for individual model comparison.

## Application Features

- Live historical transaction simulation
- Side-by-side fraud detection systems
- Individual model predictions
- Historical model performance dashboard
- Manual transaction screening
- Real transaction screening by ID
- Transaction decision explanations
- FastAPI backend
- Streamlit frontend

## Historical Performance

Both systems were evaluated using 777,339 historical test transactions containing 1,360 fraudulent transactions.

| Metric | Hybrid | Ensemble |
|---|---:|---:|
| Accuracy | 99.89% | 99.92% |
| Precision | 66.75% | 72.59% |
| Recall | 77.35% | 83.53% |
| F1 Score | 71.66% | 77.68% |
| Fraud Detected | 1,052 | 1,136 |
| False Positives | 524 | 429 |

These metrics represent saved historical evaluation results.

## Dataset

The project uses the Transactions Fraud Datasets available on Kaggle:

https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets

The cleaned dataset contains 8,914,963 transactions and 13,332 fraud cases.

- Training: 2010–2017
- Validation: 2018
- Testing: 2019

## Installation

Clone the repository:

```bash
git clone https://github.com/nischaltimalsina7/FraudShield-AI.git
cd FraudShield-AI
```

Create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset Preparation

Download and extract the required dataset files into the `data` directory:

- transactions_data.csv
- cards_data.csv
- users_data.csv
- train_fraud_labels.json

Generate the cleaned dataset and chronological splits:

```bash
python src/Prepare_data/clean_data.py
python src/Prepare_data/prepare_data.py
```

The dataset files are not included in the GitHub repository.

## Running the Application

Start the backend:

```bash
python -m uvicorn backend.main:app --port 8000
```

In a separate terminal with the virtual environment activated, start the frontend:

```bash
python -m streamlit run frontend/app.py
```

Application: http://localhost:8501

API documentation: http://localhost:8000/docs

## Testing

```bash
python -m pytest tests/ -v
```

Latest local integration results:

- 70 passed
- 0 failed
- 1 skipped

## Known Limitations

- Some trained models produce scikit-learn version compatibility warnings.
- Exact reproduction of saved Transformer predictions remains unresolved on the locally reconstructed dataset.
- The Transformer achieved 99.88% decision agreement with saved predictions across 5,000 sampled transactions.
- Manual input screening uses unsupervised models because complete customer and transaction history is unavailable.
- Historical simulation does not represent a live banking environment.

See `COMBINED_SYSTEMS.md` and `src/README.md` for additional technical documentation.

## Academic Project

SUNY Brockport

CSC 434 – Artificial Intelligence

Fall 2026

FraudShield AI is an academic prototype developed for educational and research purposes. It is not intended for production financial decision-making.