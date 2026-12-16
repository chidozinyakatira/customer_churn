# Which telecom customers are about to leave?

A churn analysis of 7,043 telecom customers: SQL to explore, logistic regression to rank who is at risk.

## Results (1,409 customers the model had not seen)
| Threshold | Accuracy | Churners caught | Flagged who did leave |
|---|---|---|---|
| 0.50 (default) | 80.6% | 55.9% | 65.7% |
| 0.31 (chosen) | 75.7% | 74.9% | 52.9% |

- ROC-AUC is 0.842.
- The riskiest 20% of customers include 49.7% of all churners.
- Month-to-month customers churn at 42.7%, against 2.8% on two-year contracts.

## Why the lower threshold?
Predicting that nobody leaves already scores 73.5% accuracy, so accuracy alone says little.
The threshold was chosen on the training data to catch at least 75% of churners,
accepting more false alarms. This assumes a missed customer costs more than an unneeded retention offer.

## Recommendation
Start retention offers with the highest-risk month-to-month customers, and test the offers
against a control group to see whether they reduce churn.

## Limitations
One historical snapshot with no dates, so performance over time is untested.
The model shows association, not what causes customers to leave.

## Run
    pip install -r requirements.txt
    python churn.py

Data: IBM Telco Customer Churn sample dataset.
