from src.modules.generation import generate_answer

def test_generation_runs():
    ans = generate_answer("What is this?", [{"text": "This is a test context.", "doc_id":"x", "chunk_id":0, "score":1.0, "rank":1}])
    assert isinstance(ans, str)
