import pytest
from src.modules.retrieval import retrieve

def test_retrieve_without_index():
    with pytest.raises(Exception):
        retrieve("hello", top_k=3)
