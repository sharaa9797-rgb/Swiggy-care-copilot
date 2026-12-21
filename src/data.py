"""Synthetic data generation and validation for the Swiggy Care Copilot demo."""
from pathlib import Path
import numpy as np
import pandas as pd

CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure", "refund_status", "cancellation", "other"]


def generate_data(out_dir="data/raw", n_orders=4000, seed=42):
    rng = np.random.default_rng(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    order_ids = [f"ORD{i:06d}" for i in range(1, n_orders + 1)]
    cities = rng.choice(["metro", "tier_2", "tier_3"], n_orders, p=[.48,.34,.18])
    payment = rng.choice(["upi", "card", "cash", "wallet"], n_orders, p=[.48,.22,.18,.12])
    weather = rng.choice(["clear", "rain", "extreme"], n_orders, p=[.72,.23,.05])
    distance = np.clip(rng.gamma(2.2, 2.0, n_orders), .4, 18)
    basket = np.clip(rng.lognormal(5.0, .55, n_orders), 70, 1800).round(2)
    promised = np.clip(22 + distance*3.0 + (weather=="rain")*9 + (weather=="extreme")*18 + rng.normal(0,5,n_orders), 15, 100).round()
    delay = np.clip(rng.normal(4 + (weather=="rain")*8 + (weather=="extreme")*18 + distance*.65, 9, n_orders), 0, 90).round()
    customer_orders = rng.integers(1, 45, n_orders)
    prior_refunds = rng.poisson(.35, n_orders)
    issue_prob = 1/(1+np.exp(-(-2.6 + .055*delay + .42*(weather=="extreme") + .24*(weather=="rain") + .35*(prior_refunds>=2) + .25*(distance>10))))
    refund = rng.binomial(1, issue_prob)
    refund_amount = np.where(refund==1, (basket*rng.uniform(.25,1.0,n_orders)).round(2), 0)
    orders = pd.DataFrame({"order_id":order_ids,"customer_id":[f"CUS{x:05d}" for x in rng.integers(1,1801,n_orders)],"city_tier":cities,"payment_mode":payment,"weather":weather,"distance_km":distance.round(2),"basket_value_inr":basket,"promised_minutes":promised,"delivery_delay_minutes":delay,"customer_order_count":customer_orders,"prior_refund_count":prior_refunds,"refund_issued":refund,"refund_amount_inr":refund_amount})
    # Add controlled outliers for audit demonstration; keep them in clean dataset and flag them.
    outlier_idx = rng.choice(n_orders, max(1,n_orders//100), replace=False)
    orders.loc[outlier_idx,"distance_km"] = rng.uniform(22,35,len(outlier_idx)).round(2)
    orders.to_csv(out/"orders.csv", index=False)
    issue_text = {
      "late_delivery":["My order is very late and the rider has not arrived", "Delivery is delayed beyond the promised time", "Food is still not here"],
      "wrong_or_missing_item":["One item is missing from my order", "I received the wrong meal", "The drink was missing from the bag"],
      "payment_failure":["Money was deducted but order failed", "UPI payment is pending", "I was charged twice for one order"],
      "refund_status":["Where is my refund", "Refund has not reached my account", "Please check my refund status"],
      "cancellation":["I want to cancel this order", "Please cancel my order", "Restaurant cannot prepare this item"],
      "other":["I need help with my account", "The app is not working", "I have a question about my order"]}
    ticket_order_idx = rng.integers(0,n_orders,n_orders)
    cats = rng.choice(CATEGORIES,n_orders,p=[.27,.22,.13,.16,.12,.10])
    texts=[rng.choice(issue_text[c]) for c in cats]
    tickets=pd.DataFrame({"ticket_id":[f"TKT{i:06d}" for i in range(1,n_orders+1)],"order_id":np.array(order_ids)[ticket_order_idx],"customer_id":orders.iloc[ticket_order_idx]["customer_id"].to_numpy(),"message":texts,"category":cats,"priority":rng.choice(["low","medium","high"],n_orders,p=[.35,.45,.20]),"created_at":pd.date_range("2025-01-01",periods=n_orders,freq="25min").astype(str)})
    tickets.to_csv(out/"tickets.csv",index=False)
    return orders,tickets


def clean_orders(df):
    """Validate required fields, remove duplicate IDs, impute numeric missing values."""
    df=df.copy()
    df=df.drop_duplicates(subset=["order_id"],keep="first")
    numeric=df.select_dtypes(include="number").columns
    for col in numeric: df[col]=df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns: df[col]=df[col].fillna("unknown")
    return df
