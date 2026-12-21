# Swiggy Care Copilot — Synthetic Case Study

> Educational project inspired by a food-delivery customer-care workflow. This is **not affiliated with Swiggy** and uses entirely synthetic data, not Swiggy customer/order records.

## Project objective
Predict refund risk, triage customer support tickets, retrieve policy guidance, maintain conversation memory, and expose the workflow through FastAPI.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
pytest -q
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Repository structure

- `data/raw/`: generated synthetic orders, tickets and policy text.
- `data/processed/`: cleaned datasets and engineered features.
- `src/`: data, feature, segmentation, prediction, NLP, retrieval, agent and memory modules.
- `models/`: trained model artifacts and configuration.
- `docs/`: audit, model, retrieval, agent, API and model-card reports.
- `app.py`: FastAPI application.
- `run_pipeline.py`: reproducible end-to-end training and reporting pipeline.

## Data generation and quality

The pipeline generates 4,000 orders and 4,000 tickets with seed 42. It validates unique order IDs and missing values. Outliers are identified using the IQR rule and retained rather than silently removed. The data are synthetic and do not represent actual company operations.

## Machine-learning approach

Refund risk: Logistic Regression, Random Forest and optional XGBoost candidates; stratified 80/20 split; 5-fold stratified CV on training data; champion selected using CV F1. Threshold is selected using out-of-fold training probabilities with INR 15 false-positive and INR 120 false-negative costs. The held-out test set is evaluated only after model and threshold selection.

Ticket triage: text cleaning, TF-IDF n-grams, Logistic Regression and Linear SVM; macro-F1 and classification report.

Segmentation: StandardScaler + K-Means, k=2..6, silhouette score.

Policy retrieval: fixed-size chunk baseline, TF-IDF cosine-similarity semantic proxy and keyword baseline. Sentence Transformers can be added for genuine dense semantic embeddings; this offline version explicitly does not claim TF-IDF is a transformer embedding model.

## API examples

### Health
`GET /health`

### Ticket triage
```bash
curl -X POST http://127.0.0.1:8000/triage -H 'Content-Type: application/json' -d '{"message":"My order is late"}'
```

### Refund risk
`POST /predict-risk` expects an `order` object with the training feature fields: city_tier, payment_mode, weather, distance_km, basket_value_inr, promised_minutes, delivery_delay_minutes, customer_order_count, prior_refund_count. Additional raw order fields are acceptable.

### Agent
```bash
curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"customer_id":"CUS00001","order_id":"ORD000001","message":"My delivery is late"}'
```

## Results
Run `python run_pipeline.py` to generate actual metrics in `docs/`. Do not copy placeholder metrics into a presentation; use the generated reports from your own run.

## Tests

Run `pytest -q` for component tests and `python test_api.py` while the API server is running for endpoint smoke tests.

## Eight-point completion checklist
- [x] Synthetic orders and ticket data generation (4,000 each)
- [x] Data cleaning, audit and outlier flags
- [x] Feature engineering and K-Means segmentation
- [x] Refund-risk model comparison and threshold cost analysis
- [x] NLP ticket classification
- [x] Policy retrieval and out-of-scope fallback
- [x] Agent orchestration and conversation memory
- [x] FastAPI endpoints and documentation

## Monitoring signals
1. Refund-risk prevalence changes by more than 20% week-over-week.
2. Reviewed ticket-classification macro-F1 falls below 0.75.
3. Labelled policy QA Hit@1 falls below 0.80.
4. False-negative cost or error rates materially diverge by city tier/payment mode.

## Limitations and responsible use
This project is a classroom/demo prototype. Synthetic labels are generated from assumptions, not operational evidence. Do not use its predictions to approve or deny real refunds. A real deployment requires authorised data, privacy review, security controls, human escalation, calibration, fairness evaluation and production monitoring.

## GitHub submission
Create a public repository, then run:
```bash
git init
git add .
git commit -m "Build synthetic Swiggy Care Copilot end-to-end"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/swiggy-care-copilot.git
git push -u origin main
```
