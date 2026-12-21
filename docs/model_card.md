# Model card

## Intended use
Educational demonstration of customer-care triage on synthetic data.

## Not intended for
Real refund decisions, customer surveillance, production deployment or representing actual Swiggy systems.

## Data
4,000 simulated orders and 4,000 simulated tickets generated with seed 42. No real customer records.

## Metrics
See `model_report.md` and `text_report.md`; reported metrics are synthetic holdout metrics, not real-world performance.

## Fairness and limitations
Audit error rates by city tier and payment mode before any real use. Synthetic distributions can encode arbitrary assumptions and cannot establish fairness. Human review is required for consequential decisions.

## Monitoring signals
1. Alert if weekly refund-risk prevalence shifts by >20% relative to baseline.
2. Alert if ticket classifier macro-F1 on reviewed samples falls below 0.75.
3. Alert if policy retrieval Hit@1 on a labelled QA set falls below 0.80.
4. Monitor false-negative cost and complaints by city tier/payment mode.

## Observed demo performance caution
The generated held-out refund model has low precision (approximately 0.19 in the reproducible seed-42 run), despite higher recall. This would create many false-positive reviews and is not suitable for automated refund decisions. The synthetic ticket classifier's perfect score is likely inflated by repeated templated examples and should not be interpreted as real-world NLP quality.
