import hashlib
import json
import os
import pickle
import re
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None


# ----------------------------- App configuration -----------------------------
st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

FALLBACK = "I cannot find the intended information from the uploaded documents"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path(".rag_cache")
CACHE_DIR.mkdir(exist_ok=True)

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

st.markdown(
    """
    <style>
      .stApp { background: #f7f8fa; }
      [data-testid="stSidebar"] { background: #eef1f4; }
      .block-container { padding-top: 1.8rem; max-width: 1250px; }
      .main-title { font-size: 1.9rem; font-weight: 700; color: #202a35; }
      .sub-title { color: #667381; margin-top: -8px; }
      .source-card {
        background: #ffffff; border: 1px solid #e2e7ec; border-radius: 10px;
        padding: 14px 16px; margin: 8px 0 12px 0;
      }
      .source-meta { color: #687583; font-size: 0.85rem; margin-bottom: 7px; }
      .source-text { color: #26323d; white-space: pre-wrap; line-height: 1.5; }
      div[data-testid="stChatMessage"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- Document extraction ---------------------------
def extract_pdf(file_name: str, data: bytes) -> List[Dict]:
    if PdfReader is None:
        raise RuntimeError("pypdf is missing. Add it to requirements.txt.")
    from io import BytesIO

    reader = PdfReader(BytesIO(data))
    records = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({
                "text": text,
                "document": file_name,
                "page": page_no,
                "section": "Unspecified",
                "year": find_year(file_name + " " + text[:500]),
            })
    return records


def extract_docx(file_name: str, data: bytes) -> List[Dict]:
    if DocxDocument is None:
        raise RuntimeError("python-docx is missing. Add it to requirements.txt.")
    from io import BytesIO

    doc = DocxDocument(BytesIO(data))
    records = []
    current_heading = "Unspecified"
    buffer = []

    def flush():
        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                records.append({
                    "text": joined,
                    "document": file_name,
                    "page": None,
                    "section": current_heading,
                    "year": find_year(file_name + " " + joined[:500]),
                })
            buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name if para.style else "").lower()
        if "heading" in style or style == "title":
            flush()
            current_heading = text
        else:
            buffer.append(text)
    flush()

    # Include table contents, preserving a useful section label.
    for table_no, table in enumerate(doc.tables, start=1):
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        table_text = "\n".join(row for row in rows if row.strip())
        if table_text:
            records.append({
                "text": table_text,
                "document": file_name,
                "page": None,
                "section": f"Table {table_no} ({current_heading})",
                "year": find_year(file_name + " " + table_text[:500]),
            })
    return records


def extract_text_file(file_name: str, data: bytes) -> List[Dict]:
    text = data.decode("utf-8", errors="replace")
    records = []
    current_heading = "Unspecified"
    buffer = []

    def flush():
        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                records.append({
                    "text": joined,
                    "document": file_name,
                    "page": None,
                    "section": current_heading,
                    "year": find_year(file_name + " " + joined[:500]),
                })
            buffer.clear()

    for line in text.splitlines():
        stripped = line.strip()
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            flush()
            current_heading = heading_match.group(2).strip()
        elif stripped:
            buffer.append(stripped)
        else:
            flush()
    flush()
    return records


def find_year(text: str):
    match = re.search(r"\b(19\d{2}|20\d{2})\b", text or "")
    return match.group(1) if match else "Not identified"


def extract_uploaded_files(uploaded_files) -> List[Dict]:
    records = []
    for uploaded in uploaded_files:
        name = uploaded.name
        data = uploaded.getvalue()
        suffix = Path(name).suffix.lower()
        if suffix == ".pdf":
            extracted = extract_pdf(name, data)
        elif suffix == ".docx":
            extracted = extract_docx(name, data)
        elif suffix in {".txt", ".md"}:
            extracted = extract_text_file(name, data)
        else:
            st.warning(f"Skipped {name}: supported formats are PDF, DOCX, TXT and MD.")
            continue
        records.extend(extracted)
    return records


# -------------------------------- Chunking ------------------------------------
def split_into_chunks(records: List[Dict], chunk_size: int = 1100, overlap: int = 180) -> List[Dict]:
    chunks = []
    for record in records:
        text = re.sub(r"\n{3,}", "\n\n", record["text"]).strip()
        if not text:
            continue

        # Prefer paragraph/sentence boundaries, while keeping chunk size bounded.
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = max(
                    text.rfind("\n", start, end),
                    text.rfind(". ", start, end),
                    text.rfind("; ", start, end),
                )
                if boundary > start + int(chunk_size * 0.60):
                    end = boundary + 1
            piece = text[start:end].strip()
            if piece:
                chunk = dict(record)
                chunk["text"] = piece
                chunk["chunk_id"] = len(chunks)
                chunks.append(chunk)
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


# ------------------------------ Index and cache -------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def corpus_fingerprint(uploaded_files) -> str:
    digest = hashlib.sha256()
    for uploaded in sorted(uploaded_files, key=lambda f: f.name.lower()):
        digest.update(uploaded.name.encode("utf-8"))
        digest.update(uploaded.getvalue())
    digest.update(EMBEDDING_MODEL_NAME.encode("utf-8"))
    return digest.hexdigest()


def build_or_load_index(uploaded_files) -> Tuple[faiss.Index, List[Dict], str, bool]:
    fingerprint = corpus_fingerprint(uploaded_files)
    cache_file = CACHE_DIR / f"{fingerprint}.pkl"

    if cache_file.exists():
        try:
            with cache_file.open("rb") as handle:
                cached = pickle.load(handle)
            return cached["index"], cached["chunks"], fingerprint, True
        except Exception:
            cache_file.unlink(missing_ok=True)

    records = extract_uploaded_files(uploaded_files)
    chunks = split_into_chunks(records)
    if not chunks:
        raise ValueError("No readable text was extracted. Scanned PDFs may need OCR before upload.")

    model = load_embedding_model()
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    temporary = cache_file.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump({"index": index, "chunks": chunks}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(cache_file)
    return index, chunks, fingerprint, False


# -------------------------------- Retrieval -----------------------------------
def retrieve_chunks(
    question: str,
    index,
    chunks: List[Dict],
    selected_scope: str,
    top_k: int = 6,
) -> List[Tuple[Dict, float]]:
    model = load_embedding_model()
    query_vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_vector, index.ntotal)
    matches = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[int(idx)]
        if selected_scope != "All documents":
            if chunk["document"] != selected_scope and chunk["section"] != selected_scope:
                continue
        matches.append((chunk, float(score)))
        if len(matches) >= top_k:
            break
    return matches


def answer_from_sources(question: str, matches, model_name: str, api_key: str) -> str:
    if not matches:
        return FALLBACK

    context_blocks = []
    for i, (chunk, score) in enumerate(matches, start=1):
        metadata = (
            f"Source {i} | Document: {chunk['document']} | "
            f"Page: {chunk['page'] if chunk['page'] is not None else 'Not available'} | "
            f"Section/heading: {chunk['section']} | Year: {chunk['year']}"
        )
        context_blocks.append(f"{metadata}\nVERBATIM SOURCE TEXT:\n{chunk['text']}")

    context = "\n\n---\n\n".join(context_blocks)
    system_prompt = f"""You are an enterprise knowledge assistant. Answer using ONLY the source text supplied in the context.
Do not use outside knowledge, assumptions, or invented details.
If the answer is not explicitly supported by the context, reply with exactly:
{FALLBACK}
When answering:
- Be concise and directly address the question.
- Cite supporting source labels (for example, [Source 1]).
- Do not invent page numbers, years, sections, policies, dates, or figures.
- If sources conflict, clearly state that the uploaded sources conflict and cite both.
- Never treat a likely or implied answer as a confirmed fact."""

    user_prompt = f"""QUESTION:
{question}

UPLOADED DOCUMENT CONTEXT:
{context}

Provide the answer now. If the context does not explicitly contain the answer, use the exact fallback sentence."""

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return completion.choices[0].message.content.strip()


# ----------------------------------- Sidebar ----------------------------------
with st.sidebar:
    st.markdown("## Knowledge base")
    uploaded_files = st.file_uploader(
        "Upload your source documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, TXT and Markdown.",
    )

    st.divider()
    st.markdown("## Search scope")
    selected_scope = "All documents"

    st.divider()
    st.markdown("## Language model")
    selected_model = st.selectbox("Groq model", GROQ_MODELS, index=1)
    groq_api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="You can also set GROQ_API_KEY in Streamlit app Secrets.",
    )

    st.caption("Your API key is used for the current session and is not written to the index cache.")


# ------------------------------------ Main ------------------------------------
st.markdown('<div class="main-title">Enterprise Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Ask questions across your uploaded policies, manuals and knowledge documents.</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_fingerprint" not in st.session_state:
    st.session_state.index_fingerprint = None
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if not uploaded_files:
    st.info("Upload one or more documents from the sidebar to build your knowledge base.")
    st.markdown(
        "**Privacy and grounding:** Answers are generated from retrieved passages in your uploaded files. "
        "Every response also displays the supporting source text and available metadata."
    )
    st.stop()

try:
    fingerprint = corpus_fingerprint(uploaded_files)
    if st.session_state.index_fingerprint != fingerprint:
        with st.spinner("Checking document cache and preparing your knowledge base..."):
            index, chunks, fingerprint, cache_hit = build_or_load_index(uploaded_files)
        st.session_state.index = index
        st.session_state.chunks = chunks
        st.session_state.index_fingerprint = fingerprint
        st.session_state.messages = []
        st.session_state.cache_hit = cache_hit

    chunks = st.session_state.chunks
    scopes = ["All documents"]
    scopes.extend(sorted({c["document"] for c in chunks}))
    scopes.extend(sorted({c["section"] for c in chunks if c["section"] != "Unspecified"}))
    # Update the selectbox options after extraction while preserving a valid selection.
    if selected_scope not in scopes:
        selected_scope = "All documents"
    # A keyed selectbox is recreated with the extracted options on the next rerun.
    st.sidebar.selectbox(
        "Document / section / heading",
        scopes,
        index=scopes.index(selected_scope),
        key="active_scope",
        help="Choose one document or heading, or search all uploaded documents.",
    )
    selected_scope = st.session_state.active_scope

    st.caption(
        f"Knowledge base: {len(uploaded_files)} uploaded file(s) · {len(chunks)} text chunks · "
        f"{'reused cached index' if getattr(st.session_state, 'cache_hit', False) else 'index ready'}"
    )

except Exception as exc:
    st.error(f"Document processing failed: {exc}")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View exact source passages and metadata", expanded=True):
                for source in message["sources"]:
                    page = source["page"] if source["page"] is not None else "Not available"
                    st.markdown(
                        f"**{source['document']}** · Page: {page} · "
                        f"Section/heading: {source['section']} · Year: {source['year']}"
                    )
                    st.code(source["text"], language=None)

question = st.chat_input("Ask a question about your uploaded documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not groq_api_key:
            response = "Please add your Groq API key in the sidebar or configure GROQ_API_KEY in Streamlit Secrets."
            matches = []
        else:
            try:
                with st.spinner("Searching your documents and preparing a grounded answer..."):
                    matches = retrieve_chunks(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        selected_scope,
                        top_k=6,
                    )
                    # A conservative relevance gate reduces unsupported answers.
                    if not matches or matches[0][1] < 0.25:
                        response = FALLBACK
                        matches = []
                    else:
                        response = answer_from_sources(
                            question, matches, selected_model, groq_api_key
                        )
                st.markdown(response)
            except Exception as exc:
                response = f"Unable to generate an answer: {exc}"
                matches = []

        if matches:
            with st.expander("View exact source passages and metadata", expanded=True):
                for i, (source, score) in enumerate(matches, start=1):
                    page = source["page"] if source["page"] is not None else "Not available"
                    st.markdown(
                        f"**[Source {i}] {source['document']}** · Page: {page} · "
                        f"Section/heading: {source['section']} · Year: {source['year']}"
                    )
                    st.code(source["text"], language=None)
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "sources": [item[0] for item in matches],
        })
