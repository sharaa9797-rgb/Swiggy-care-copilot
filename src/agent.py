from src.classify import classify_ticket
from src.predict import predict_risk
from src.retrieval import answer_policy
from src.memory import ConversationMemory
import pandas as pd
class CareAgent:
    def __init__(self, orders_path="data/processed/orders_clean.csv"):
        self.orders=pd.read_csv(orders_path).set_index("order_id") if __import__('os').path.exists(orders_path) else pd.DataFrame()
        self.memory=ConversationMemory()
    def ask(self, customer_id, message, order_id=None):
        self.memory.add("user",message)
        if order_id:
            self.memory.facts["last_order_id"] = order_id
        if order_id is None: order_id=self.memory.facts.get("last_order_id")
        category=classify_ticket(message)["category"]
        order_context={}
        risk={"status":"not_run"}
        if order_id and not self.orders.empty and order_id in self.orders.index:
            row=self.orders.loc[order_id].to_dict()
            if not customer_id or str(row.get("customer_id"))==str(customer_id):
                order_context={"order_id":order_id,"customer_id":row.get("customer_id")}
                risk=predict_risk(row)
            else:
                order_context={"status":"order/customer mismatch; details withheld"}
        policy=answer_policy(message)
        response={"ticket_category":category,"order":order_context,"refund_risk":risk,"policy_answer":policy["answer"],"policy_sources":policy["sources"]}
        self.memory.add("assistant",str(response)); response["memory"]=self.memory.recall()
        return response
