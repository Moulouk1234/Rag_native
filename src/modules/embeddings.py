from typing import List, Dict, Any, Tuple
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from .config import settings
from ..utils.constants import FAISS_INDEX_FILE, METADATA_FILE
from ..utils.helpers import ensure_dir, save_json, load_json
from ..utils.logging import get_logger

logger = get_logger("embeddings")

def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(settings.EMBEDDING_MODEL)

def embed_texts(embedder: SentenceTransformer, texts: List[str]) -> np.ndarray:
    vectors = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
    return vectors.astype("float32")

def create_faiss_index(vectors: np.ndarray) -> faiss.Index:
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine if normalized => inner product
    index.add(vectors)
    return index

def save_index(index: faiss.Index, metadata: Dict[str, Any], index_dir: Path) -> None:
    ensure_dir(index_dir)
    faiss.write_index(index, str(index_dir / FAISS_INDEX_FILE))
    save_json(index_dir / METADATA_FILE, metadata)

def load_index(index_dir: Path) -> Tuple[faiss.Index, Dict[str, Any]]:
    index_path = index_dir / FAISS_INDEX_FILE
    meta_path = index_dir / METADATA_FILE
    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Index or metadata not found. Upload documents first.")
    index = faiss.read_index(str(index_path))
    metadata = load_json(meta_path)
    return index, metadata
