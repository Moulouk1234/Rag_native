from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import uuid

from ..modules.config import settings
from ..modules.ingestion import load_document
from ..modules.chunking import chunk_text
from ..modules.embeddings import get_embedder, embed_texts, create_faiss_index, save_index, load_index
from ..modules.retrieval import retrieve
from ..modules.generation import generate_answer
from ..utils.helpers import ensure_dir

app = FastAPI(title="RAG FastAPI")

ensure_dir(settings.DOCS_DIR)
ensure_dir(settings.CHUNKS_DIR)
ensure_dir(settings.INDEX_DIR)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload_document")
async def upload_document(file: UploadFile = File(...)):
    # save file
    suffix = Path(file.filename).suffix.lower()
    doc_id = f"{Path(file.filename).stem}_{uuid.uuid4().hex[:8]}"
    save_path = settings.DOCS_DIR / f"{doc_id}{suffix}"

    content = await file.read()
    save_path.write_bytes(content)

    # load + chunk
    _, text = load_document(save_path)
    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(status_code=400, detail="Empty document after extraction.")

    # build metadata chunks
    all_chunks = []
    for i, ch in enumerate(chunks):
        all_chunks.append({
            "doc_id": doc_id,
            "chunk_id": i,
            "text": ch
        })

    # merge with existing index if exists
    try:
        index, metadata = load_index(settings.INDEX_DIR)
        existing = metadata.get("chunks", [])
        merged_chunks = existing + all_chunks
    except Exception:
        index = None
        merged_chunks = all_chunks

    # embed and (re)create index
    embedder = get_embedder()
    vectors = embed_texts(embedder, [c["text"] for c in merged_chunks])
    new_index = create_faiss_index(vectors)

    metadata = {"chunks": merged_chunks}
    save_index(new_index, metadata, settings.INDEX_DIR)

    return {"message": "uploaded_and_indexed", "doc_id": doc_id, "n_chunks": len(all_chunks)}

@app.get("/list_documents")
def list_documents():
    docs = []
    for p in settings.DOCS_DIR.glob("*"):
        if p.is_file():
            docs.append(p.name)
    return {"documents": docs}

@app.post("/query")
def query(req: QueryRequest):
    results = retrieve(req.query, top_k=req.top_k)
    answer = generate_answer(req.query, results)
    return {"query": req.query, "answer": answer, "sources": results}
