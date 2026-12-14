
# FraudShield AI

Intelligent Payment Card Fraud Detection and Transaction Decision System.

## Overview

FraudShield AI combines six machine learning and deep learning models into a unified fraud detection system. It evaluates payment card transactions and assigns one of three decisions:

- APPROVE: Low-risk transaction.
- VERIFY: Suspicious transaction requiring verification.
- DENY: High-risk transaction.

The system includes a FastAPI backend, a Streamlit dashboard, individual model evaluations, and a unified decision mechanism.

## Machine Learning Models

| Model | Category |
|---|---|
| Logistic Regression | Supervised Learning |
| LightGBM | Supervised Learning |
| Random Forest | Supervised Learning |
| Isolation Forest | Unsupervised Learning |
| MiniBatch K-Means | Unsupervised Learning |
| Tabular Transformer | Deep Learning |

## System Architecture

```mermaid
flowchart TD
    A[Transaction] --> B[Data Preprocessing]
    B --> C[Logistic Regression]
    B --> D[LightGBM]
    B --> E[Random Forest]
    B --> F[Isolation Forest]
    B --> G[MiniBatch K-Means]
    B --> H[Transformer]
    C --> I[Unified Decision System]
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J[APPROVE]
    I --> K[VERIFY]
    I --> L[DENY]
```

## Dataset

The project uses the Transactions Fraud Datasets from Kaggle.

https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets

| Dataset | Transactions | Fraudulent |
|---|---:|---:|
| Training | 7,203,025 | 10,343 |
| Validation | 934,599 | 1,629 |
| Testing | 777,339 | 1,360 |
| Total | 8,914,963 | 13,332 |

## Unified Decision System

The system combines equal-weight model voting and normalized model risk scores.

Each model evaluates the transaction independently. The unified system combines their outputs into a final risk score.

| Risk Score | Decision |
|---|---|
| Below 0.492542 | APPROVE |
| 0.492542 to below 0.697439 | VERIFY |
| 0.697439 or above | DENY |

The thresholds shown are rounded. The application uses the full-precision thresholds stored in the evaluation configuration.

## Model Evaluation

Results on 777,339 test transactions:

| Model | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Logistic Regression | 36.51% | 89.63% | 51.88% |
| LightGBM | 53.94% | 78.09% | 63.80% |
| Random Forest | 47.52% | 80.88% | 59.86% |
| Isolation Forest | 1.28% | 2.35% | 1.66% |
| MiniBatch K-Means | 1.71% | 46.40% | 3.30% |
| Transformer | 63.71% | 86.62% | 73.42% |
| Unified System | 73.53% | 81.69% | 77.39% |

### Unified System Performance

| Metric | Result |
|---|---:|
| Accuracy | 99.92% |
| Precision | 73.53% |
| Recall | 81.69% |
| F1 Score | 77.39% |
| Denial Precision | 92.39% |
| True Positives | 1,111 |
| True Negatives | 775,579 |
| False Positives | 400 |
| False Negatives | 249 |

### Transaction Decisions

| Decision | Total | Fraudulent | Legitimate |
|---|---:|---:|---:|
| APPROVE | 775,828 | 249 | 775,579 |
| VERIFY | 1,064 | 698 | 366 |
| DENY | 447 | 413 | 34 |

The unified system achieved higher precision and F1 score than any individual model in this evaluation.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- LightGBM
- PyTorch
- FastAPI
- Streamlit
- Joblib
- Pytest

## Main Project Files

```text
FraudShield-AI/
├── backend/
│   ├── advanced.py
│   ├── main.py
│   └── unified.py
├── frontend/
│   └── app.py
├── ML/
│   ├── collect_unified_predictions.py
│   ├── evaluate_unified.py
│   ├── supervised/
│   └── unsupervised/
├── models/
├── src/
│   ├── Prepare_data/
│   ├── models/
│   └── results/
├── results/
│   └── unified_evaluation.json
├── tests/
│   └── test_unified.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/nischaltimalsina7/FraudShield-AI.git
cd FraudShield-AI
```

Create and activate a virtual environment on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Data Preparation

Download the dataset from Kaggle and prepare it using the scripts in `src/Prepare_data/`.

The application requires the prepared dataset splits, including `data/splits/test.parquet` and `data/splits/features.json`.

Large dataset and prediction files are excluded from Git.

## Run the Application

Start the backend:

```bash
python -m uvicorn backend.main:app --port 8000
```

In a second terminal, start the frontend:

```bash
python -m streamlit run frontend/app.py
```

Open:

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Application information |
| GET | /health | Health check |
| GET | /random-test-id | Select a test transaction |
| POST | /predict-unified/{transaction_id} | Evaluate a transaction |

## Reproduce Evaluation

With the prepared datasets and trained models available:

```bash
python -m ML.collect_unified_predictions
python -m ML.evaluate_unified
```

Evaluation results are saved in:

`results/unified_evaluation.json`

## Testing

```bash
python -m pytest tests/ -v
```

Current test results: 9 passed.

## Limitations

- The dataset is highly imbalanced.
- Test recall is below the target of 85%.
- The unified risk score is not a calibrated fraud probability.
- Unsupervised models have limited individual detection performance.
- Some saved model components generate scikit-learn version compatibility warnings.
- The application simulates fraud detection using historical transactions and is not intended for production banking.

## Academic Project

CSC 434 - Artificial Intelligence

SUNY Brockport
