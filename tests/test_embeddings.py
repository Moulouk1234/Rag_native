import numpy as np
from src.modules.embeddings import create_faiss_index

def test_create_index():
    vecs = np.random.rand(5, 10).astype("float32")
    idx = create_faiss_index(vecs)
    assert idx.ntotal == 5
