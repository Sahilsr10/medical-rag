"""Core RAG engine for Medical Research RAG using PyMuPDF, PubMedBERT, FAISS, and Groq."""

import os
import pickle
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import faiss
import fitz  # PyMuPDF
import numpy as np
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────
# 1. PDF INGESTION
# ─────────────────────────────────────────────────────────────


def _extract_year(raw_meta: Dict[str, Any], first_page_text: str) -> str:
    """Extract a 4-digit publication/creation year from PDF metadata or page 1 text."""
    creation_date = str(raw_meta.get("creationDate", "") or "")
    meta_match = re.search(r"(?:D:)?((?:19|20)\d{2})", creation_date)
    if meta_match:
        return meta_match.group(1)

    text_match = re.search(r"\b((?:19|20)\d{2})\b", first_page_text or "")
    if text_match:
        return text_match.group(1)

    return "Unknown"


def process_pdf_file(pdf_path: str) -> List[Document]:
    """Load non-empty pages from a PDF file and attach citation metadata."""
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    documents: List[Document] = []
    try:
        with fitz.open(str(pdf_file)) as fitz_doc:
            raw_meta = fitz_doc.metadata or {}
            first_page_text = fitz_doc[0].get_text() if fitz_doc.page_count > 0 else ""

            year = _extract_year(raw_meta, first_page_text)
            title = (raw_meta.get("title") or "").strip() or pdf_file.stem.replace("_", " ").replace("-", " ")
            authors = (raw_meta.get("author") or "").strip() or "Unknown"
            doi = (raw_meta.get("subject") or "").strip() or "Unknown"

            for page_idx in range(fitz_doc.page_count):
                text = fitz_doc[page_idx].get_text().strip()
                if not text:
                    continue
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source_file": pdf_file.name,
                            "file_type": "pdf",
                            "page": page_idx + 1,
                            "paper_title": title,
                            "authors": authors,
                            "year": year,
                            "doi": doi,
                        },
                    )
                )
    except Exception as exc:
        raise RuntimeError(f"Failed to load {pdf_file.name}: {exc}") from exc

    return documents


# ─────────────────────────────────────────────────────────────
# 2. CHUNKING
# ─────────────────────────────────────────────────────────────


def split_documents(
    documents: List[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 100,
) -> List[Document]:
    """Split loaded PDF pages into overlapping chunks for semantic retrieval."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


# ─────────────────────────────────────────────────────────────
# 3. EMBEDDING MANAGER
# ─────────────────────────────────────────────────────────────


class EmbeddingManager:
    """PubMedBERT embeddings — domain-tuned on 33M PubMed abstracts (768-dim)."""

    MODEL_NAME = "NeuML/pubmedbert-base-embeddings"
    DIM = 768

    def __init__(self) -> None:
        self.model: Optional[SentenceTransformer] = None

    def load(self, status_callback: Optional[Callable[[str], None]] = None) -> None:
        if self.model is not None:
            return
        if status_callback:
            status_callback("Loading PubMedBERT embedding model…")
        self.model = SentenceTransformer(self.MODEL_NAME)

    def embed(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call load() before embed()")
        if not texts:
            return np.empty((0, self.DIM), dtype=np.float32)
        vecs = self.model.encode(
            texts,
            show_progress_bar=False,
            batch_size=batch_size,
            normalize_embeddings=True,
        )
        return np.asarray(vecs, dtype=np.float32).reshape(len(texts), -1)


# ─────────────────────────────────────────────────────────────
# 4. VECTOR STORE (FAISS)
# ─────────────────────────────────────────────────────────────


class VectorStore:
    """FAISS flat inner-product index (cosine similarity via normalized vectors)."""

    INDEX_FILE = "index.faiss"
    META_FILE = "metadata.pkl"
    DIM = 768

    def __init__(self, persist_dir: str = "./data/vector_store", dim: int = DIM) -> None:
        self.dim = dim
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._index_path = self.persist_dir / self.INDEX_FILE
        self._meta_path = self.persist_dir / self.META_FILE

        if self._index_path.exists() and self._meta_path.exists():
            self._index = faiss.read_index(str(self._index_path))
            with open(self._meta_path, "rb") as f:
                self._records: List[Dict[str, Any]] = pickle.load(f)
        else:
            self._index = faiss.IndexFlatIP(self.dim)
            self._records = []

    def _save(self) -> None:
        faiss.write_index(self._index, str(self._index_path))
        with open(self._meta_path, "wb") as f:
            pickle.dump(self._records, f)

    def count(self) -> int:
        return int(self._index.ntotal)

    def indexed_files(self) -> set[str]:
        return {
            r["metadata"].get("source_file", "")
            for r in self._records
            if r["metadata"].get("source_file")
        }

    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> None:
        """Add LangChain Document chunks and their normalized embeddings to FAISS."""
        if not documents:
            return
        vecs = np.asarray(embeddings, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(documents) or vecs.shape[1] != self.dim:
            raise ValueError(
                f"Expected embeddings shape ({len(documents)}, {self.dim}), got {vecs.shape}"
            )
        vecs = np.ascontiguousarray(vecs)
        self._index.add(vecs)
        for doc in documents:
            self._records.append(
                {
                    "text": doc.page_content,
                    "metadata": dict(doc.metadata),
                }
            )
        self._save()

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> Dict[str, List[List[Any]]]:
        """Return top-k matches with clamped cosine similarity and distance."""
        if self.count() == 0 or top_k <= 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "similarities": [[]],
            }

        k = min(top_k, self.count())
        vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, self.dim)
        vec = np.ascontiguousarray(vec)

        scores, indices = self._index.search(vec, k)

        ids: List[str] = []
        docs: List[str] = []
        metas: List[Dict[str, Any]] = []
        dists: List[float] = []
        sims: List[float] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self._records):
                continue
            sim = max(0.0, min(1.0, float(score)))
            rec = self._records[idx]
            ids.append(str(idx))
            docs.append(rec["text"])
            metas.append(rec["metadata"])
            sims.append(sim)
            dists.append(1.0 - sim)

        return {
            "ids": [ids],
            "documents": [docs],
            "metadatas": [metas],
            "distances": [dists],
            "similarities": [sims],
        }

    def delete_file(self, source_file: str) -> None:
        """Remove all chunks for source_file and rebuild the FAISS index from surviving vectors."""
        keep_indices = [
            i
            for i, rec in enumerate(self._records)
            if rec["metadata"].get("source_file") != source_file
        ]
        if len(keep_indices) == len(self._records):
            return

        new_index = faiss.IndexFlatIP(self.dim)
        if keep_indices:
            kept_vecs = np.vstack([self._index.reconstruct(i) for i in keep_indices]).astype(
                np.float32
            )
            new_index.add(np.ascontiguousarray(kept_vecs))

        self._records = [self._records[i] for i in keep_indices]
        self._index = new_index
        self._save()


# ─────────────────────────────────────────────────────────────
# 5. RETRIEVER
# ─────────────────────────────────────────────────────────────


class RAGRetriever:
    """Cosine-similarity retriever backed by FAISS and PubMedBERT embeddings."""

    def __init__(self, vector_store: VectorStore, embedding_manager: Any) -> None:
        self.vs = vector_store
        self.em = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.45,
    ) -> List[Dict[str, Any]]:
        if self.vs.count() == 0 or not query or not query.strip():
            return []

        q_emb = self.em.embed([query.strip()])[0]
        results = self.vs.query(q_emb, top_k=top_k)

        retrieved: List[Dict[str, Any]] = []
        if results["documents"] and results["documents"][0]:
            rank = 0
            for doc_id, doc, meta, dist, sim in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
                results["similarities"][0],
            ):
                if sim >= min_similarity:
                    rank += 1
                    retrieved.append(
                        {
                            "id": doc_id,
                            "content": doc,
                            "metadata": meta,
                            "distance": dist,
                            "similarity": round(sim, 4),
                            "rank": rank,
                        }
                    )

        return retrieved


# ─────────────────────────────────────────────────────────────
# 6. RAG PIPELINE
# ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a biomedical AI research assistant.

Answer the question ONLY using the research paper excerpts provided in CONTEXT.
Cite every factual claim inline as [Authors, Year] (or [SourceFile, p. X] when authors are Unknown).
If multiple papers support a claim, cite all of them.
If the context does not answer the question, reply:
"The uploaded papers do not cover this topic." """


def rag_answer(
    query: str,
    retriever: RAGRetriever,
    llm: ChatGroq,
    top_k: int = 5,
    min_similarity: float = 0.45,
) -> Dict[str, Any]:
    """Run retrieval + citation-grounded answer generation."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    docs = retriever.retrieve(query, top_k=top_k, min_similarity=min_similarity)

    if not docs:
        return {
            "answer": "The uploaded papers do not contain relevant information for this query.",
            "sources": [],
            "confidence": 0.0,
            "retrieved_count": 0,
        }

    ctx_parts: List[str] = []
    for doc in docs:
        m = doc["metadata"]
        page_str = f", p. {m['page']}" if m.get("page") else ""
        header = (
            f"[Source {doc['rank']}: {m.get('authors', 'Unknown')}, "
            f"{m.get('year', 'Unknown')}{page_str} — "
            f"{m.get('paper_title', m.get('source_file', 'Unknown'))}]"
        )
        ctx_parts.append(f"{header}\n{doc['content']}")
    context = "\n\n---\n\n".join(ctx_parts)

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION: {query.strip()}\n\n"
                "Write a clear, concise answer with inline citations for every claim:"
            )
        ),
    ]

    response = llm.invoke(messages)
    answer_text = str(getattr(response, "content", response)).strip()

    avg_similarity = sum(d["similarity"] for d in docs) / len(docs)
    avg_similarity = max(0.0, min(1.0, avg_similarity))

    sources = [
        {
            "source_file": d["metadata"].get("source_file", "Unknown"),
            "authors": d["metadata"].get("authors", "Unknown"),
            "year": d["metadata"].get("year", "Unknown"),
            "title": d["metadata"].get("paper_title", "Unknown"),
            "page": d["metadata"].get("page"),
            "similarity": d["similarity"],
            "rank": d["rank"],
        }
        for d in docs
    ]

    return {
        "answer": answer_text,
        "sources": sources,
        "confidence": round(avg_similarity, 3),
        "retrieved_count": len(docs),
    }


# ─────────────────────────────────────────────────────────────
# 7. HELPERS
# ─────────────────────────────────────────────────────────────


def index_uploaded_pdf(
    pdf_bytes: bytes,
    filename: str,
    vector_store: VectorStore,
    embedding_manager: Any,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Extract PDF text, chunk, embed with PubMedBERT, and add to FAISS."""
    if not pdf_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        if status_callback:
            status_callback(f"📄 Loading {filename}…")
        pages = process_pdf_file(tmp_path)
        for doc in pages:
            doc.metadata["source_file"] = filename

        if not pages:
            raise ValueError(
                f"No extractable text found in '{filename}'. Scanned image PDFs require OCR."
            )

        if status_callback:
            status_callback("✂️ Splitting into chunks…")
        chunks = split_documents(pages)
        if not chunks:
            raise ValueError(f"No text chunks produced from '{filename}'.")

        if status_callback:
            status_callback(f"🧠 Generating embeddings for {len(chunks)} chunks…")
        texts = [c.page_content for c in chunks]
        embeddings = embedding_manager.embed(texts)

        if status_callback:
            status_callback("💾 Indexing into FAISS…")
        vector_store.add_documents(chunks, embeddings)

        return {
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks),
        }
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
