import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="RAG UI", layout="wide")
st.title("📄 RAG ")

tab1, tab2 = st.tabs(["📤 Upload", "❓ Query"])

with tab1:
    st.subheader("Upload document")
    f = st.file_uploader("Choose PDF / TXT / DOCX", type=["pdf", "txt", "docx"])
    if f and st.button("Upload and Process"):
        files = {"file": (f.name, f.getvalue())}
        r = requests.post(f"{API_URL}/upload_document", files=files)
        st.write(r.json())

    st.subheader("Documents indexés")
    if st.button("Refresh list"):
        r = requests.get(f"{API_URL}/list_documents")
        st.write(r.json())

with tab2:
    st.subheader("Ask a question")
    q = st.text_input("Question")
    top_k = st.slider("Top K chunks", 1, 10, 5)

    if st.button("Search") and q.strip():
        payload = {"query": q, "top_k": top_k}
        r = requests.post(f"{API_URL}/query", json=payload)
        data = r.json()

        st.markdown("### ✅ Answer")
        st.write(data.get("answer", ""))

        st.markdown("### 📌 Retrieved passages")
        for s in data.get("sources", []):
            st.markdown(f"**Doc:** {s.get('doc_id')} — **Score:** {s.get('score'):.4f}")
            st.write(s.get("text"))
            st.divider()
