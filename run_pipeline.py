from pathlib import Path
import json, pandas as pd
from src.data import generate_data, clean_orders
from src.features import build_features
from src.segments import fit_segments
from src.predict import train_refund_model
from src.classify import train_ticket_classifier
from src.retrieval import evaluate_retrieval

def main():
    for d in ['data/raw','data/processed','models','docs']: Path(d).mkdir(parents=True,exist_ok=True)
    orders,tickets=generate_data()
    clean=clean_orders(orders); features=build_features(clean)
    clean.to_csv('data/processed/orders_clean.csv',index=False)
    for col in ['distance_km','basket_value_inr','delivery_delay_minutes']:
        q1,q3=clean[col].quantile([.25,.75]); lo=q1-1.5*(q3-q1); hi=q3+1.5*(q3-q1)
        features[col+'_outlier_flag']=((clean[col]<lo)|(clean[col]>hi)).astype(int)
    features.to_csv('data/processed/features.csv',index=False)
    tickets.to_csv('data/processed/tickets_clean.csv',index=False)
    audit={'raw_orders':len(orders),'clean_orders':len(clean),'unique_order_ids':int(clean.order_id.nunique()),'missing_cells':int(clean.isna().sum().sum()),'duplicate_order_ids':int(clean.order_id.duplicated().sum())}
    for col in ['distance_km','basket_value_inr','delivery_delay_minutes']:
        q1,q3=clean[col].quantile([.25,.75]); lo=q1-1.5*(q3-q1); hi=q3+1.5*(q3-q1)
        audit[col+'_outlier_count']=int(((clean[col]<lo)|(clean[col]>hi)).sum())
    Path('docs/data_audit.md').write_text('# Data audit\n\nSynthetic data only. Outliers are counted and retained, not deleted.\n\n```json\n'+json.dumps(audit,indent=2)+'\n```\n')
    seg,scaler,scores,k=fit_segments(clean)
    clean.assign(customer_segment=seg.labels_).to_csv('data/processed/orders_segmented.csv',index=False)
    Path('docs/segments_report.md').write_text(f'# Customer segmentation\n\nK-Means tested k=2..6. Best silhouette score: k={k}.\n\n```json\n{json.dumps(scores,indent=2)}\n```\n')
    _,metrics,cv,costs=train_refund_model(clean)
    _,text_summary=train_ticket_classifier(tickets)
    retrieval=evaluate_retrieval(); pd.DataFrame(retrieval).to_csv('docs/retrieval_evaluation.csv',index=False)
    hit={m:{'Hit@1':float(pd.DataFrame([r for r in retrieval if r['method']==m and r['in_scope']]).hit_at_1.mean()),'Hit@3':float(pd.DataFrame([r for r in retrieval if r['method']==m and r['in_scope']]).hit_at_3.mean())} for m in ['fixed_chunk','semantic','keyword']}
    Path('docs/retrieval_report.md').write_text('# Policy retrieval report\n\nThe semantic baseline uses TF-IDF cosine similarity because it is deterministic and runs offline. Sentence-transformers is an optional upgrade. Fixed-chunk and semantic labels use the same local TF-IDF ranker in this offline demo; this is documented rather than misrepresented as a true embedding model.\n\n'+json.dumps(hit,indent=2)+'\n\nOut-of-scope questions are evaluated separately using the exact fallback: `No policy found for this question.`\n')
    Path('docs/agent_report.md').write_text('# Agent report\n\nThe agent combines ticket classification, order lookup, refund-risk inference, policy retrieval and bounded conversation memory. Durable facts are retained separately from the rolling conversation buffer. This is a deterministic mock-LLM workflow, not a production generative model.\n')
    Path('docs/api_log.md').write_text('# API test log\n\nRun `python test_api.py` after pipeline training to execute local endpoint tests. Example requests are also in README.\n')
    Path('docs/model_card.md').write_text('# Model card\n\n## Intended use\nEducational demonstration of customer-care triage on synthetic data.\n\n## Not intended for\nReal refund decisions, customer surveillance, production deployment or representing actual Swiggy systems.\n\n## Data\n4,000 simulated orders and 4,000 simulated tickets generated with seed 42. No real customer records.\n\n## Metrics\nSee `model_report.md` and `text_report.md`; reported metrics are synthetic holdout metrics, not real-world performance.\n\n## Fairness and limitations\nAudit error rates by city tier and payment mode before any real use. Synthetic distributions can encode arbitrary assumptions and cannot establish fairness. Human review is required for consequential decisions.\n\n## Monitoring signals\n1. Alert if weekly refund-risk prevalence shifts by >20% relative to baseline.\n2. Alert if ticket classifier macro-F1 on reviewed samples falls below 0.75.\n3. Alert if policy retrieval Hit@1 on a labelled QA set falls below 0.80.\n4. Monitor false-negative cost and complaints by city tier/payment mode.\n')
    print('PIPELINE COMPLETE',audit,metrics,'ticket_macro_f1=',text_summary['test_macro_f1'],'retrieval=',hit)

if __name__=='__main__': main()
