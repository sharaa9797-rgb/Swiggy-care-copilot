"""Policy retrieval: fixed chunks, TF-IDF semantic proxy, keyword scoring.
Optional sentence-transformers can replace the TF-IDF proxy in production.
"""
from pathlib import Path
import re, json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICIES=[
("P001","Late delivery","If an order is later than the promised delivery time, apologise and check live order status. Escalate severe delays to a support specialist. A delay alone does not guarantee a refund."),
("P002","Missing or wrong item","For missing or incorrect items, ask the customer to identify the affected item. Eligible cases may receive a partial refund or replacement after verification."),
("P003","Payment failure","If payment is deducted but the order is not confirmed, check the payment status. Do not ask the customer to pay again while a transaction is pending. Escalate unresolved transactions."),
("P004","Refund timelines","Approved refunds are initiated to the original payment method. Bank or payment-provider processing times vary. Support can check refund initiation status but must not promise an exact arrival date."),
("P005","Cancellation","Cancellation eligibility depends on order preparation status. Check the order state before confirming cancellation or any applicable charge."),
("P006","Food quality and safety","For food quality or safety concerns, apologise, capture the issue details and escalate promptly. Do not make medical claims or ask the customer to consume the food."),
("P007","Account and app issues","For account or app issues, collect the error message and device/app context. Never request passwords, OTPs or full payment credentials.")]
QUESTIONS=[("late order","P001"),("my food has not arrived","P001"),("missing item from bag","P002"),("wrong item delivered","P002"),("money deducted order failed","P003"),("upi payment pending","P003"),("when will refund reach bank","P004"),("check refund status","P004"),("cancel my order","P005"),("food quality complaint","P006"),("app login error","P007"),("tell me a movie review","OUT_OF_SCOPE")]

def _chunks(text, size=55, overlap=10):
    words=text.split(); return [" ".join(words[i:i+size]) for i in range(0,len(words),size-overlap)]

def retrieve(query, method="semantic", top_k=3):
    docs=[{"policy_id":pid,"title":title,"text":body} for pid,title,body in POLICIES]
    q=query.lower()
    if method=="keyword":
        terms=set(re.findall(r"[a-z]+",q)); scores=[len(terms & set(re.findall(r"[a-z]+",d["text"].lower()+" "+d["title"].lower())))/max(1,len(terms)) for d in docs]
    elif method=="fixed_chunk":
        chunks=[]
        for d in docs:
            for chunk in _chunks(d["title"]+". "+d["text"],size=28,overlap=5):
                chunks.append((d,chunk))
        corpus=[c[1] for c in chunks]
        v=TfidfVectorizer(ngram_range=(1,2),stop_words="english"); mat=v.fit_transform(corpus+[q]); raw=cosine_similarity(mat[-1],mat[:-1]).ravel()
        best={}
        for (doc,chunk),score in zip(chunks,raw): best[doc["policy_id"]]=max(best.get(doc["policy_id"],0),float(score))
        docs=[d for d in docs if d["policy_id"] in best]; scores=[best[d["policy_id"]] for d in docs]
    else:
        corpus=[d["title"]+" "+d["text"] for d in docs]
        v=TfidfVectorizer(ngram_range=(1,2),stop_words="english"); mat=v.fit_transform(corpus+[q]); scores=cosine_similarity(mat[-1],mat[:-1]).ravel()
    ix=sorted(range(len(docs)),key=lambda i:scores[i],reverse=True)[:top_k]
    return [{**docs[i],"score":float(scores[i])} for i in ix if scores[i]>0]

def answer_policy(query):
    hits=retrieve(query,"semantic",3)
    if not hits: return {"answer":"No policy found for this question.","sources":[]}
    best=hits[0]
    # Deterministic mock LLM: quote/summarise only the retrieved policy text.
    return {"answer":best["text"],"sources":[{"policy_id":best["policy_id"],"title":best["title"]}]}

def evaluate_retrieval():
    rows=[]
    for method in ["fixed_chunk","semantic","keyword"]:
        for q,expected in QUESTIONS:
            hits=retrieve(q,method,3)
            ids=[h["policy_id"] for h in hits]
            rows.append({"method":method,"question":q,"expected":expected,"in_scope":expected!="OUT_OF_SCOPE","hit_at_1":int(expected!="OUT_OF_SCOPE" and bool(ids) and ids[0]==expected),"hit_at_3":int(expected!="OUT_OF_SCOPE" and expected in ids),"reject_out_of_scope":int(expected=="OUT_OF_SCOPE" and not ids)})
    return rows
