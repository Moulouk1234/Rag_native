from dataclasses import dataclass
from pathlib import Path
import os

@dataclass(frozen=True)
class Settings:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATA_DIR = PROJECT_ROOT / "data"
    DOCS_DIR = DATA_DIR / "documents"
    CHUNKS_DIR = DATA_DIR / "chunks"
    INDEX_DIR = DATA_DIR / "index"

    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "google/flan-t5-base"

    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 150
    TOP_K_DEFAULT = 5

settings = Settings()
