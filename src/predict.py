"""Refund-risk model training and inference."""
from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV, ParameterSampler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score,classification_report
from src.features import build_features

FEATURES=["city_tier","payment_mode","weather","distance_km","basket_value_inr","promised_minutes","delivery_delay_minutes","customer_order_count","prior_refund_count","delay_ratio","is_severe_delay","is_bad_weather","high_value_order","repeat_customer","refund_history_rate"]
TARGET="refund_issued"

def train_refund_model(df, model_dir="models", report_dir="docs", seed=42):
    Path(model_dir).mkdir(exist_ok=True); Path(report_dir).mkdir(exist_ok=True)
    d=build_features(df); X=d[FEATURES]; y=d[TARGET]
    cat=["city_tier","payment_mode","weather"]; num=[c for c in FEATURES if c not in cat]
    pre=ColumnTransformer([("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat),("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num)])
    models={"logistic_regression":LogisticRegression(max_iter=1500,class_weight="balanced",random_state=seed),"random_forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight="balanced",random_state=seed,n_jobs=-1)}
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=seed)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    rows=[]; fitted={}
    for name,est in models.items():
        pipe=Pipeline([("preprocess",pre),("model",est)])
        scores=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring="f1",n_jobs=-1)
        pipe.fit(Xtr,ytr); fitted[name]=pipe
        rows.append({"model":name,"cv_f1_mean":float(scores.mean()),"cv_f1_std":float(scores.std())})
    # Hyperparameter searches run only on the training split (never on held-out test data).
    tune_cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed)
    lr_pipe=Pipeline([("preprocess",pre),("model",LogisticRegression(max_iter=1500,class_weight="balanced",random_state=seed))])
    grid=GridSearchCV(lr_pipe,{"model__C":[0.1,1.0,3.0]},cv=tune_cv,scoring="f1",n_jobs=-1)
    grid.fit(Xtr,ytr)
    fitted["logistic_regression_grid"] = grid.best_estimator_
    rows.append({"model":"logistic_regression_grid","cv_f1_mean":float(grid.best_score_),"cv_f1_std":0.0})
    rf_pipe=Pipeline([("preprocess",pre),("model",RandomForestClassifier(class_weight="balanced",random_state=seed,n_jobs=-1))])
    random_search=RandomizedSearchCV(rf_pipe,{"model__n_estimators":[120,200,300],"model__max_depth":[None,5,10],"model__min_samples_leaf":[2,3,5]},n_iter=5,cv=tune_cv,scoring="f1",random_state=seed,n_jobs=-1)
    random_search.fit(Xtr,ytr)
    fitted["random_forest_randomized"] = random_search.best_estimator_
    rows.append({"model":"random_forest_randomized","cv_f1_mean":float(random_search.best_score_),"cv_f1_std":0.0})
    (Path(report_dir)/"hyperparameter_search.json").write_text(json.dumps({"grid_search_best_params":grid.best_params_,"randomized_search_best_params":random_search.best_params_},indent=2))
    # Optional XGBoost candidate; it is not required to run the project.
    try:
        from xgboost import XGBClassifier
        ratio=max(1.0,float((ytr==0).sum()/max(1,(ytr==1).sum())))
        pipe=Pipeline([("preprocess",pre),("model",XGBClassifier(n_estimators=220,max_depth=4,learning_rate=.05,subsample=.9,colsample_bytree=.9,eval_metric="logloss",random_state=seed,n_jobs=4,scale_pos_weight=ratio))])
        scores=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring="f1",n_jobs=1); pipe.fit(Xtr,ytr); fitted["xgboost"]=pipe
        rows.append({"model":"xgboost","cv_f1_mean":float(scores.mean()),"cv_f1_std":float(scores.std())})
    except Exception as e:
        (Path(report_dir)/"xgboost_note.txt").write_text(f"XGBoost candidate skipped: {e}\n")
    # Champion selected on training CV only, before test evaluation.
    results=pd.DataFrame(rows).sort_values("cv_f1_mean",ascending=False)
    champion_name=results.iloc[0]["model"]; champion=fitted[champion_name]
    # Threshold selection uses out-of-fold training probabilities only.
    from sklearn.model_selection import cross_val_predict
    oof=cross_val_predict(champion,Xtr,ytr,cv=cv,method="predict_proba",n_jobs=1)[:,1]
    costs=[]
    for t in [.2,.3,.4,.5]:
        pred=(oof>=t).astype(int); fp=int(((pred==1)&(ytr.to_numpy()==0)).sum()); fn=int(((pred==0)&(ytr.to_numpy()==1)).sum())
        costs.append({"threshold":t,"false_positives":fp,"false_negatives":fn,"estimated_cost_inr":fp*15+fn*120,"oof_f1":float(f1_score(ytr,pred,zero_division=0))})
    threshold=min(costs,key=lambda z:z["estimated_cost_inr"])["threshold"]
    # Final test set is touched only after champion and threshold are fixed.
    proba=champion.predict_proba(Xte)[:,1]; pred=(proba>=threshold).astype(int)
    metrics={"champion":champion_name,"threshold":threshold,"test_precision":float(precision_score(yte,pred,zero_division=0)),"test_recall":float(recall_score(yte,pred,zero_division=0)),"test_f1":float(f1_score(yte,pred,zero_division=0)),"test_roc_auc":float(roc_auc_score(yte,proba)),"confusion_matrix":confusion_matrix(yte,pred).tolist(),"test_rows":len(yte),"positive_rate":float(y.mean())}
    joblib.dump(champion,Path(model_dir)/"refund_model.pkl")
    (Path(model_dir)/"refund_config.json").write_text(json.dumps({"features":FEATURES,"threshold":threshold,"champion":champion_name},indent=2))
    results.to_csv(Path(report_dir)/"refund_cv_comparison.csv",index=False)
    (Path(report_dir)/"refund_threshold_analysis.json").write_text(json.dumps(costs,indent=2))
    report = "# Refund-risk model report\n\nSynthetic dataset; results are demonstration-only.\n\n## Cross-validation comparison\n\n" + results.to_markdown(index=False) + "\n\n## Test metrics (held-out once)\n\n```json\n" + json.dumps(metrics,indent=2) + "\n```\n\nThreshold costs use INR 15 per false positive and INR 120 per false negative. Threshold selected from out-of-fold training predictions before test evaluation.\n"
    (Path(report_dir)/"model_report.md").write_text(report)
    return champion,metrics,results,costs

def predict_risk(order:dict, model_path="models/refund_model.pkl", config_path="models/refund_config.json"):
    model=joblib.load(model_path); cfg=json.loads(Path(config_path).read_text())
    df=pd.DataFrame([order]); from src.features import build_features
    x=build_features(df)[cfg["features"]]; p=float(model.predict_proba(x)[0,1])
    return {"refund_probability":round(p,4),"risk_level":"high" if p>=cfg["threshold"] else "low","threshold":cfg["threshold"]}
