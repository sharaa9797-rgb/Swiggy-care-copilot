from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import json
from src.predict import predict_risk
from src.classify import classify_ticket
from src.agent import CareAgent
app=FastAPI(title="Swiggy Care Copilot (Synthetic Demo)",version="1.0.0",description="Educational simulated customer-care copilot. Not affiliated with Swiggy.")
agent=None
class RiskRequest(BaseModel): order: dict
class TriageRequest(BaseModel): message: str=Field(min_length=2,max_length=2000)
class AskRequest(BaseModel): customer_id: str|None=None; order_id: str|None=None; message: str=Field(min_length=2,max_length=2000)
@app.on_event("startup")
def startup():
    global agent
    if Path("models/refund_model.pkl").exists() and Path("models/ticket_classifier.pkl").exists(): agent=CareAgent()
@app.get("/health")
def health(): return {"status":"ok","model_version":"1.0.0","demo":"synthetic_data"}
@app.post("/predict-risk")
def risk(req:RiskRequest):
    try:return predict_risk(req.order)
    except Exception as e: raise HTTPException(status_code=400,detail=str(e))
@app.post("/triage")
def triage(req:TriageRequest):
    try:return classify_ticket(req.message)
    except Exception as e: raise HTTPException(status_code=503,detail="Classifier not trained; run python run_pipeline.py first")
@app.post("/ask")
def ask(req:AskRequest):
    if agent is None: raise HTTPException(status_code=503,detail="Models not trained; run python run_pipeline.py first")
    return agent.ask(req.customer_id,req.message,req.order_id)
