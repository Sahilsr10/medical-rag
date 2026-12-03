"""Unit tests for PDF ingestion, FAISS VectorStore, retriever filtering, and RAG Q&A."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HAS_RAG_DEPS = (
    importlib.util.find_spec("faiss") is not None
    and importlib.util.find_spec("fitz") is not None
)

if HAS_RAG_DEPS:
    import fitz
    from langchain_core.documents import Document

    from rag_pipeline import (
        RAGRetriever,
        VectorStore,
        _extract_year,
        index_uploaded_pdf,
        process_pdf_file,
        rag_answer,
    )


class FakeEmbeddingManager:
    """Deterministic normalized 4-dim embeddings for offline FAISS tests."""

    DIM = 4

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            vec = np.array(
                [
                    float(lowered.count("cardiac") + lowered.count("heart") + 0.1),
                    float(lowered.count("lactate") + 0.1),
                    float(lowered.count("diabetes") + 0.1),
                    1.0,
                ],
                dtype=np.float32,
            )
            vec /= np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


class FakeLLM:
    """Minimal LLM stub returning a deterministic cited answer."""

    def invoke(self, messages):
        return SimpleNamespace(content="- ER stress drives remodeling [Doe, 2023].")


@unittest.skipUnless(HAS_RAG_DEPS, "Requires faiss-cpu and pymupdf (pip install -r requirements.txt)")
class RagPipelineTests(unittest.TestCase):
    def test_extract_year_parses_pdf_creation_date_before_text(self) -> None:
        self.assertEqual(
            _extract_year({"creationDate": "D:20230501120000Z"}, "Historical note 1995"),
            "2023",
        )
        self.assertEqual(_extract_year({}, "Published in 2021."), "2021")
        self.assertEqual(_extract_year({}, "No year here"), "Unknown")

    def test_process_pdf_skips_blank_pages_and_handles_empty_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "sample.pdf"
            doc = fitz.open()
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Cardiac ER stress drives heart failure remodeling.")
            doc.new_page()  # blank page should be skipped
            doc.set_metadata(
                {"title": "ER Stress Study", "author": "Dr. Jane Doe", "creationDate": "D:20230410Z"}
            )
            doc.save(str(pdf_path))
            doc.close()

            pages = process_pdf_file(str(pdf_path))
            self.assertEqual(len(pages), 1)
            self.assertEqual(pages[0].metadata["page"], 1)
            self.assertEqual(pages[0].metadata["year"], "2023")
            self.assertEqual(pages[0].metadata["authors"], "Dr. Jane Doe")

            # Empty/image-only PDF must raise a clean ValueError instead of crashing FAISS
            blank_pdf = Path(tmpdir) / "blank.pdf"
            bdoc = fitz.open()
            bdoc.new_page()
            bdoc_bytes = bdoc.tobytes()
            bdoc.close()
            blank_pdf.write_bytes(bdoc_bytes)

            vs = VectorStore(persist_dir=str(Path(tmpdir) / "vs"), dim=4)
            with self.assertRaises(ValueError):
                index_uploaded_pdf(bdoc_bytes, "blank.pdf", vs, FakeEmbeddingManager())

    def test_vector_store_persistence_and_delete_file_consistency(self) -> None:
        em = FakeEmbeddingManager()
        docs_a = [
            Document(
                page_content="Cardiac heart failure mechanisms",
                metadata={"source_file": "paper_a.pdf", "authors": "Doe", "year": "2023", "page": 1, "paper_title": "Paper A"},
            )
        ]
        docs_b = [
            Document(
                page_content="Diabetes insulin signaling",
                metadata={"source_file": "paper_b.pdf", "authors": "Smith", "year": "2022", "page": 2, "paper_title": "Paper B"},
            )
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            vs = VectorStore(persist_dir=tmpdir, dim=4)
            vs.add_documents(docs_a, em.embed([d.page_content for d in docs_a]))
            vs.add_documents(docs_b, em.embed([d.page_content for d in docs_b]))
            self.assertEqual(vs.count(), 2)
            self.assertEqual(vs.indexed_files(), {"paper_a.pdf", "paper_b.pdf"})

            vs.delete_file("paper_a.pdf")
            self.assertEqual(vs.count(), 1)
            self.assertEqual(vs.indexed_files(), {"paper_b.pdf"})

            # Reload from disk and verify surviving vector is still searchable
            reloaded = VectorStore(persist_dir=tmpdir, dim=4)
            self.assertEqual(reloaded.count(), 1)
            retriever = RAGRetriever(reloaded, em)
            hits = retriever.retrieve("diabetes", top_k=5, min_similarity=0.50)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["metadata"]["source_file"], "paper_b.pdf")

    def test_min_similarity_direction_and_rag_answer(self) -> None:
        em = FakeEmbeddingManager()
        docs = [
            Document(
                page_content="Cardiac heart failure and ER stress",
                metadata={"source_file": "heart.pdf", "authors": "Doe", "year": "2023", "page": 3, "paper_title": "Heart Study"},
            ),
            Document(
                page_content="Diabetes mellitus glucose metabolism",
                metadata={"source_file": "diabetes.pdf", "authors": "Lee", "year": "2021", "page": 1, "paper_title": "Diabetes Study"},
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            vs = VectorStore(persist_dir=tmpdir, dim=4)
            vs.add_documents(docs, em.embed([d.page_content for d in docs]))
            retriever = RAGRetriever(vs, em)

            strict = retriever.retrieve("cardiac heart", top_k=5, min_similarity=0.95)
            lenient = retriever.retrieve("cardiac heart", top_k=5, min_similarity=0.10)
            self.assertGreaterEqual(len(lenient), len(strict))

            result = rag_answer("cardiac heart", retriever, FakeLLM(), top_k=5, min_similarity=0.80)
            self.assertGreaterEqual(result["retrieved_count"], 1)
            self.assertEqual(result["sources"][0]["page"], 3)
            self.assertIn("[Doe, 2023]", result["answer"])

            empty_res = rag_answer("unrelated", retriever, FakeLLM(), top_k=5, min_similarity=0.9999)
            self.assertEqual(empty_res["retrieved_count"], 0)
            self.assertEqual(empty_res["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
