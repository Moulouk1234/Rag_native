from pathlib import Path
from typing import Tuple
from PyPDF2 import PdfReader
from docx import Document
from ..utils.constants import SUPPORTED_EXTENSIONS
from ..utils.logging import get_logger

logger = get_logger("ingestion")

def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n".join(pages)

def read_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join([p.text for p in doc.paragraphs])

def load_document(path: Path) -> Tuple[str, str]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension: {ext}")

    if ext == ".txt":
        text = read_txt(path)
    elif ext == ".pdf":
        text = read_pdf(path)
    elif ext == ".docx":
        text = read_docx(path)
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    doc_id = path.stem
    logger.info(f"Loaded document {path.name} (len={len(text)})")
    return doc_id, text
