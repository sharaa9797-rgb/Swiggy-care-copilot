from src.memory import ConversationMemory
from src.retrieval import answer_policy
from src.text import clean_text

def test_memory_keeps_order_fact_beyond_buffer():
    memory=ConversationMemory(max_turns=2)
    memory.add('user','Please check ORD123456')
    memory.add('assistant','I will check it')
    memory.add('user','Thanks')
    assert memory.recall()['durable_facts']['last_order_id']=='ORD123456'
    assert len(memory.recall()['recent_turns'])==2

def test_policy_out_of_scope_fallback_exact():
    assert answer_policy('Tell me a movie review')['answer']=='No policy found for this question.'

def test_text_cleaning_removes_url_and_punctuation():
    cleaned=clean_text('My order is late! Visit https://example.com')
    assert 'https' not in cleaned and '!' not in cleaned
