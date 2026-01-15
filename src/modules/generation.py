from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

from .config import settings

_tokenizer = None
_model = None

def _load_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(settings.LLM_MODEL)
        _model = AutoModelForSeq2SeqLM.from_pretrained(settings.LLM_MODEL)

def generate_answer(question: str, contexts: List[Dict]) -> str:
    _load_model()
    context_text = "\n\n".join([f"- {c['text']}" for c in contexts])

    prompt = (
        "Answer the question using ONLY the context.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\nAnswer:"
    )

    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )
    return _tokenizer.decode(out[0], skip_special_tokens=True).strip()
