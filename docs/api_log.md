# API smoke-test log

Executed locally on 2026-12-20 after training the synthetic models. All smoke-test requests returned HTTP 200.

| Endpoint | Test | Result |
|---|---|---|
| `GET /health` | Health and model version | Passed |
| `POST /triage` | Late delivery message | `late_delivery` |
| `POST /triage` | Payment deducted/order failed | `payment_failure` |
| `POST /triage` | Refund status message | `refund_status` |
| `POST /ask` | Refund policy question | Returned policy P004 and memory state |
| `POST /predict-risk` | First generated order | Returned probability 0.5525; high risk at 0.4 threshold |

These are local tests against synthetic demo data, not a production integration test.

To repeat: run `uvicorn app:app --reload` in one terminal and `python test_api.py` in another.
