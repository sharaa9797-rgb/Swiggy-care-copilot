from collections import deque
class ConversationMemory:
    """Short rolling buffer plus durable key facts extracted deterministically."""
    def __init__(self, max_turns=4): self.buffer=deque(maxlen=max_turns); self.facts={}
    def add(self, role, text):
        self.buffer.append({"role":role,"text":text})
        import re
        m=re.search(r"\b(ORD\d{6})\b",text.upper())
        if m:self.facts["last_order_id"]=m.group(1)
        m=re.search(r"\b(CUS\d{5})\b",text.upper())
        if m:self.facts["customer_id"]=m.group(1)
        if "vegetarian" in text.lower():self.facts["dietary_preference"]="vegetarian"
    def recall(self): return {"recent_turns":list(self.buffer),"durable_facts":dict(self.facts)}
