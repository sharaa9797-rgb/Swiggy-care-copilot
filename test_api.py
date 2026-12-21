"""Lightweight local API smoke tests. Start uvicorn in another terminal first."""
import urllib.request,json
BASE="http://127.0.0.1:8000"
def call(path,method="GET",body=None):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(BASE+path,data=data,headers={"Content-Type":"application/json"},method=method)
    with urllib.request.urlopen(req) as r:return json.loads(r.read())
if __name__=="__main__":
    print("health",call("/health"))
    for msg in ["My food is late","Money deducted but order failed","Where is my refund"]: print("triage",msg,call("/triage","POST",{"message":msg}))
    print("ask",call("/ask","POST",{"customer_id":"CUS00001","message":"Where is my refund?"}))
    import pandas as pd
    sample=pd.read_csv("data/processed/orders_clean.csv").iloc[0].to_dict()
    print("risk",call("/predict-risk","POST",{"order":sample}))
