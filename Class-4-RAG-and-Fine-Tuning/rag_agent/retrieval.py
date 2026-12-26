"""Dense retrieval over a single PDF: text extraction, chunking, embedding, FAISS index.

The index is built on the first query and stored on disk. The file name of the
stored index is derived from everything that determines its content, so a change
of paper, embedding model or chunk size leads to a rebuild instead of a stale hit.
"""

import hashlib
import io
import json
import os
import threading
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from google import genai
from google.genai import types
from pypdf import PdfReader

CHUNK_SIZE = 1000  # characters
CHUNK_OVERLAP = 200  # characters
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768
EMBEDDING_BATCH_SIZE = 32  # texts per request


@dataclass(frozen=True)
class Chunk:
    """A window of the document text and the pages (1-based, inclusive) it covers."""

    text: str
    first_page: int
    last_page: int


@dataclass(frozen=True)
class Passage:
    """A retrieved chunk with its cosine similarity to the query."""

    chunk: Chunk
    score: float


class Embedder(Protocol):
    """Maps texts to vectors. `name` must identify the model and its settings."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dimension)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return an array of shape (dimension,)."""
        ...


class GeminiEmbedder:
    """Embeddings from the Gemini API.

    `gemini-embedding-2` has no `task_type` parameter; the retrieval role of a text
    is stated in a prefix, which differs between documents and queries.
    """

    def __init__(
        self,
        title: str,
        client: genai.Client | None = None,
        model: str = EMBEDDING_MODEL,
        dimension: int = EMBEDDING_DIMENSION,
    ) -> None:
        self.name = f"{model}/{dimension}/{title}"
        self._title = title
        self._client = client or genai.Client()
        self._model = model
        self._dimension = dimension

    def _embed(self, texts: list[str]) -> np.ndarray:
        # One Content per text: a plain list of strings is treated by this model
        # as the parts of a single input and yields one aggregated vector.
        response = self._client.models.embed_content(
            model=self._model,
            contents=[types.Content(parts=[types.Part(text=text)]) for text in texts],
            config=types.EmbedContentConfig(output_dimensionality=self._dimension),
        )
        vectors = np.array([e.values for e in response.embeddings], dtype=np.float32)
        if vectors.shape != (len(texts), self._dimension):
            raise ValueError(
                f"expected {(len(texts), self._dimension)} embeddings, got {vectors.shape}"
            )
        return vectors

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        prefixed = [f"title: {self._title} | text: {text}" for text in texts]
        batches = [
            self._embed(prefixed[i : i + EMBEDDING_BATCH_SIZE])
            for i in range(0, len(prefixed), EMBEDDING_BATCH_SIZE)
        ]
        return np.concatenate(batches)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"task: search result | query: {text}"])[0]


def download_pdf(url: str, path: Path) -> None:
    """Download a PDF to `path` unless the file is already there."""
    if path.exists():
        return
    request = urllib.request.Request(url, headers={"User-Agent": "rag-agent"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    if not content.startswith(b"%PDF-"):
        raise ValueError(f"{url} did not return a PDF")
    _write_atomically(path, content)


def read_pages(path: Path) -> list[str]:
    """Return the extracted text of every page."""
    return [page.extract_text() for page in PdfReader(path).pages]


def chunk_pages(
    pages: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    """Split the concatenated pages into windows of `size` characters.

    Consecutive windows share `overlap` characters, so any span of up to `overlap`
    characters is contained whole in at least one window. Windows may cross page
    boundaries. The last one ends at the end of the text; no further window is
    produced that would only repeat the overlap.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    text = "\n".join(pages)
    if not text.strip():
        return []
    # Offset at which each page begins; the +1 accounts for the joining newline.
    page_starts = np.cumsum([0] + [len(page) + 1 for page in pages[:-1]])

    def page_at(offset: int) -> int:
        return int(np.searchsorted(page_starts, offset, side="right"))

    chunks = []
    start = 0
    while True:
        end = min(start + size, len(text))
        chunks.append(Chunk(text[start:end], page_at(start), page_at(end - 1)))
        if end == len(text):
            return chunks
        start = end - overlap


class PdfRetriever:
    """Cosine-similarity search over the chunks of one PDF."""

    def __init__(
        self,
        pdf_path: Path,
        embedder: Embedder,
        cache_dir: Path,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self._pdf_path = pdf_path
        self._embedder = embedder
        self._cache_dir = cache_dir
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._chunks: list[Chunk] = []
        self._index: faiss.IndexFlatIP | None = None
        self._lock = threading.Lock()  # tool calls may run in parallel threads

    @property
    def cache_path(self) -> Path:
        """Location of the stored index for the current PDF, model and chunking."""
        key = json.dumps(
            {
                "pdf_sha256": hashlib.sha256(self._pdf_path.read_bytes()).hexdigest(),
                "embedder": self._embedder.name,
                "chunk_size": self._chunk_size,
                "chunk_overlap": self._chunk_overlap,
            },
            sort_keys=True,
        )
        return self._cache_dir / f"index-{hashlib.sha256(key.encode()).hexdigest()[:16]}.npz"

    def search(self, query: str, k: int) -> list[Passage]:
        """Return the `k` chunks most similar to `query`, best first."""
        with self._lock:
            if self._index is None:
                self._load_or_build()
        vector = _normalise(self._embedder.embed_query(query)[None, :])
        scores, indices = self._index.search(vector, min(k, len(self._chunks)))
        return [
            Passage(self._chunks[i], float(score))
            for i, score in zip(indices[0], scores[0], strict=True)
        ]

    def _load_or_build(self) -> None:
        path = self.cache_path
        if path.exists():
            with np.load(path) as stored:
                vectors = stored["vectors"]
                self._chunks = [Chunk(**c) for c in json.loads(str(stored["chunks"]))]
        else:
            self._chunks = chunk_pages(
                read_pages(self._pdf_path), self._chunk_size, self._chunk_overlap
            )
            if not self._chunks:
                raise ValueError(f"no text could be extracted from {self._pdf_path}")
            vectors = _normalise(
                self._embedder.embed_documents([chunk.text for chunk in self._chunks])
            )
            self._store(path, vectors)
        # Inner product of unit vectors is the cosine similarity; the search is exact.
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self._index = index

    def _store(self, path: Path, vectors: np.ndarray) -> None:
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            vectors=vectors,
            chunks=json.dumps([asdict(chunk) for chunk in self._chunks]),
        )
        _write_atomically(path, buffer.getvalue())


def _normalise(vectors: np.ndarray) -> np.ndarray:
    """Scale the rows of a (n, d) array to unit length; zero rows stay zero."""
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _write_atomically(path: Path, content: bytes) -> None:
    """Write through a temporary file so that an interruption leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
    temporary.write_bytes(content)
    temporary.replace(path)
