# Refund-risk model report

Synthetic dataset; results are demonstration-only.

## Cross-validation comparison

| model                    |   cv_f1_mean |   cv_f1_std |
|:-------------------------|-------------:|------------:|
| random_forest_randomized |     0.336969 |   0         |
| logistic_regression      |     0.324533 |   0.0189913 |
| logistic_regression_grid |     0.312111 |   0         |
| xgboost                  |     0.295276 |   0.0232272 |
| random_forest            |     0.154662 |   0.0343012 |

## Test metrics (held-out once)

```json
{
  "champion": "random_forest_randomized",
  "threshold": 0.4,
  "test_precision": 0.19162995594713655,
  "test_recall": 0.7372881355932204,
  "test_f1": 0.3041958041958042,
  "test_roc_auc": 0.6757418360753517,
  "confusion_matrix": [
    [
      315,
      367
    ],
    [
      31,
      87
    ]
  ],
  "test_rows": 800,
  "positive_rate": 0.14725
}
```

Threshold costs use INR 15 per false positive and INR 120 per false negative. Threshold selected from out-of-fold training predictions before test evaluation.
