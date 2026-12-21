import pandas as pd

def build_features(df):
    x=df.copy()
    x["delay_ratio"] = x["delivery_delay_minutes"] / x["promised_minutes"].clip(lower=1)
    x["is_severe_delay"]=(x["delivery_delay_minutes"]>=20).astype(int)
    x["is_bad_weather"]=(x["weather"]!="clear").astype(int)
    x["high_value_order"]=(x["basket_value_inr"]>=600).astype(int)
    x["repeat_customer"]=(x["customer_order_count"]>=5).astype(int)
    x["refund_history_rate"] = x["prior_refund_count"] / x["customer_order_count"].clip(lower=1)
    return x
