from pathlib import Path
import joblib, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,accuracy_score,f1_score
from src.text import clean_text

def train_ticket_classifier(tickets, model_dir="models", report_dir="docs", seed=42):
    Path(model_dir).mkdir(exist_ok=True); Path(report_dir).mkdir(exist_ok=True)
    texts=tickets.message.map(clean_text); y=tickets.category
    Xtr,Xte,ytr,yte=train_test_split(texts,y,test_size=.2,stratify=y,random_state=seed)
    candidates={"tfidf_logistic":Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2),min_df=2)),("clf",LogisticRegression(max_iter=1200,class_weight="balanced"))]),"tfidf_linear_svm":Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2),min_df=2)),("clf",LinearSVC(class_weight="balanced"))])}
    rows=[]
    for name,model in candidates.items():
        cv=cross_val_score(model,Xtr,ytr,cv=5,scoring="f1_macro"); model.fit(Xtr,ytr)
        rows.append((name,float(cv.mean()),float(cv.std()),model))
    rows.sort(key=lambda z:z[1],reverse=True); name,cvmean,cvstd,best=rows[0]
    pred=best.predict(Xte); report=classification_report(yte,pred,output_dict=True,zero_division=0)
    joblib.dump(best,Path(model_dir)/"ticket_classifier.pkl")
    # Keep a separately reusable TF-IDF vectorizer artifact for inspection.
    vec=best.named_steps["tfidf"]; joblib.dump(vec,Path(model_dir)/"vectorizer.pkl")
    summary={"champion":name,"cv_macro_f1":cvmean,"cv_std":cvstd,"test_accuracy":float(accuracy_score(yte,pred)),"test_macro_f1":float(f1_score(yte,pred,average="macro")),"classification_report":report}
    report_text = "# Ticket classification report\n\nSynthetic ticket messages; results are demonstration-only.\n\n```json\n" + __import__('json').dumps(summary,indent=2) + "\n```\n"
    (Path(report_dir)/"text_report.md").write_text(report_text)
    return best,summary

def classify_ticket(message, model_path="models/ticket_classifier.pkl"):
    model=joblib.load(model_path); return {"category":str(model.predict([clean_text(message)])[0])}
