"""
Challenge B — AI Agent for PDF Summarization and Question Answering
Ingests a PDF, chunks and embeds text, stores in FAISS,
then answers questions via RAG using an OpenAI LLM.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pdfplumber
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


@dataclass
class QAResponse:
    answer: str
    source_chunks: list[str]


class PDFAgent:
    """
    RAG-based agent for PDF ingestion, summarization, and Q&A.

    Pipeline:
      PDF → text extraction → chunking → embedding
      → FAISS vector store → similarity retrieval → LLM answer
    """

    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K = 4

    def __init__(self, model: Optional[str] = None):
        api_key = os.environ["OPENAI_API_KEY"]
        resolved_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        self.embeddings = OpenAIEmbeddings(api_key=api_key)
        self.llm = ChatOpenAI(
            api_key=api_key,
            model=resolved_model,
            temperature=0.2,
        )
        self.vectorstore: Optional[FAISS] = None
        self._full_text: str = ""

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def _extract_text(self, pdf_path: str) -> str:
        """Extract text from all pages of a PDF file."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        pages: list[str] = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append(f"[Page {i + 1}]\n{text.strip()}")

        if not pages:
            raise ValueError("Could not extract any text from the PDF.")

        return "\n\n".join(pages)

    def _build_vectorstore(self, text: str) -> None:
        """Split text into chunks, embed them, and store in FAISS."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.CHUNK_SIZE,
            chunk_overlap=self.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(text)
        documents = [Document(page_content=chunk) for chunk in chunks]
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)

    def ingest(self, pdf_path: str) -> None:
        """Load a PDF and prepare the vector store. Call this before ask()."""
        self._full_text = self._extract_text(pdf_path)
        self._build_vectorstore(self._full_text)

    # ------------------------------------------------------------------
    # Retrieval + Generation
    # ------------------------------------------------------------------

    def _retrieve(self, query: str) -> list[Document]:
        if self.vectorstore is None:
            raise RuntimeError("No PDF loaded. Call ingest() first.")
        return self.vectorstore.similarity_search(query, k=self.TOP_K)

    def _generate(self, question: str, docs: list[Document]) -> str:
        """Pass retrieved chunks as context to the LLM."""
        context = "\n\n---\n\n".join(d.page_content for d in docs)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert document analyst. "
                    "Answer questions using ONLY the context provided. "
                    "If the context does not contain enough information, "
                    "say so clearly rather than guessing."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context from document:\n{context}\n\n"
                    f"Question: {question}"
                ),
            },
        ]

        response = self.llm.invoke(messages)
        return response.content.strip()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, question: str) -> QAResponse:
        """Retrieve relevant chunks and generate a grounded answer."""
        docs = self._retrieve(question)
        answer = self._generate(question, docs)
        snippets = [d.page_content[:300] + "..." for d in docs]
        return QAResponse(answer=answer, source_chunks=snippets)

    def summarize(self) -> QAResponse:
        """Generate a high-level summary of the entire document."""
        return self.ask(
            "Provide a comprehensive summary of this document. "
            "Include the main topics, key arguments, methodology (if any), "
            "important findings, and conclusions."
        )