from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import pandas as pd

def fit_segments(df, seed=42):
    cols=["basket_value_inr","delivery_delay_minutes","customer_order_count","prior_refund_count"]
    scaler=StandardScaler(); X=scaler.fit_transform(df[cols])
    scores={k:float(silhouette_score(X,KMeans(n_clusters=k,random_state=seed,n_init=10).fit_predict(X))) for k in range(2,7)}
    best=max(scores,key=scores.get)
    model=KMeans(n_clusters=best,random_state=seed,n_init=10).fit(X)
    return model,scaler,scores,best
