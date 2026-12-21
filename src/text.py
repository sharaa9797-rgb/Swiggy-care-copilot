import re
STOP={"the","a","an","is","are","to","my","i","of","and","for","it","this","has","was","please","me","in","on","from"}
def clean_text(text):
    text=str(text).lower(); text=re.sub(r"https?://\S+|www\.\S+"," ",text); text=re.sub(r"@[\w]+|#[\w]+"," ",text); text=re.sub(r"\d+"," ",text); text=re.sub(r"[^a-z\s]"," ",text); return " ".join(w for w in text.split() if w not in STOP)
