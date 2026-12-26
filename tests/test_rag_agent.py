"""Offline tests of the RAG agent of class 4.

No model is called. `TfidfEmbedder` replaces the neural embedding model, and
`ScriptedLlm` replaces the chat model: it issues one fixed tool call and then a fixed
reply, which exercises ADK's tool loop but says nothing about answer quality.
"""

import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from google import genai
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).parents[1] / "Class-4-RAG-and-Fine-Tuning"))

from rag_agent import agent, retrieval  # noqa: E402

PAGES = [
    "The encoder is composed of a stack of six identical layers.",
    "Scaled dot-product attention divides the dot products by the square root of the key dimension.",
    "Label smoothing hurts perplexity but improves accuracy and BLEU score.",
]


class TfidfEmbedder:
    """TF-IDF vectors over a fixed corpus; counts the documents it embeds."""

    def __init__(self, corpus: list[str], name: str = "tfidf") -> None:
        self.name = name
        self.documents_embedded = 0
        self._vectorizer = TfidfVectorizer().fit(corpus)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.documents_embedded += len(texts)
        return self._vectorizer.transform(texts).toarray().astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vectorizer.transform([text]).toarray()[0].astype(np.float32)


class ScriptedLlm(BaseLlm):
    """Stub model: calls `search_paper` once, then returns a fixed reply."""

    model: str = "scripted-stub"
    query: str
    requests: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request.model_copy(deep=True))
        if len(self.requests) == 1:
            call = types.FunctionCall(name="search_paper", args={"query": self.query})
            part = types.Part(function_call=call)
        else:
            part = types.Part(text="stub reply")
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


@pytest.fixture
def pdf_path(tmp_path: Path) -> Path:
    path = tmp_path / "paper.pdf"
    with matplotlib.rc_context({"pdf.fonttype": 42}), PdfPages(path) as pdf:
        for text in PAGES:
            figure = Figure(figsize=(12, 3))
            figure.text(0.02, 0.5, text)
            pdf.savefig(figure)
    return path


@pytest.fixture
def make_retriever(pdf_path: Path, tmp_path: Path):
    def make(name: str = "tfidf", size: int = 100, overlap: int = 20):
        embedder = TfidfEmbedder(PAGES, name)
        retriever = retrieval.PdfRetriever(
            pdf_path, embedder, tmp_path / "cache", chunk_size=size, chunk_overlap=overlap
        )
        return retriever, embedder

    return make


@pytest.mark.parametrize("length", [1, 99, 100, 101, 180, 181, 500, 997])
def test_chunks_cover_the_text_without_a_redundant_tail(length: int) -> None:
    text = "".join(chr(ord("a") + i % 26) for i in range(length))
    chunks = [c.text for c in retrieval.chunk_pages([text], size=100, overlap=20)]

    assert chunks[0] + "".join(c[20:] for c in chunks[1:]) == text
    assert all(len(c) == 100 for c in chunks[:-1])
    # The last window must contribute characters beyond the overlap.
    assert len(chunks) == 1 or len(chunks[-1]) > 20


def test_chunk_page_numbers() -> None:
    chunks = retrieval.chunk_pages(["a" * 10, "b" * 10, "", "c" * 10], size=11, overlap=0)
    assert [(c.text, c.first_page, c.last_page) for c in chunks] == [
        ("a" * 10 + "\n", 1, 1),
        ("b" * 10 + "\n", 2, 2),
        ("\n" + "c" * 10, 3, 4),
    ]


def test_chunking_rejects_overlap_that_cannot_advance() -> None:
    with pytest.raises(ValueError, match="overlap"):
        retrieval.chunk_pages(["text"], size=10, overlap=10)


@pytest.mark.parametrize(
    ("query", "page"),
    [("stack of identical layers", 1), ("label smoothing perplexity", 3)],
)
def test_search_ranks_the_relevant_page_first(make_retriever, query: str, page: int) -> None:
    retriever, _ = make_retriever()
    passages = retriever.search(query, k=3)
    assert passages[0].chunk.first_page <= page <= passages[0].chunk.last_page
    scores = [p.score for p in passages]
    assert scores == sorted(scores, reverse=True)
    assert 0 < scores[0] <= 1 + 1e-6


def test_scores_are_cosine_similarities(make_retriever) -> None:
    retriever, embedder = make_retriever()
    query = "attention dot products"
    q = embedder.embed_query(query)
    for passage in retriever.search(query, k=2):
        d = embedder.embed_documents([passage.chunk.text])[0]
        expected = q @ d / (np.linalg.norm(q) * np.linalg.norm(d))
        assert passage.score == pytest.approx(expected, abs=1e-5)


def test_k_larger_than_the_index_returns_every_chunk_once(make_retriever) -> None:
    retriever, embedder = make_retriever()
    passages = retriever.search("attention", k=50)
    assert len({p.chunk for p in passages}) == len(passages) == embedder.documents_embedded


def test_index_is_built_lazily_once_and_then_read_from_disk(make_retriever) -> None:
    first, first_embedder = make_retriever()
    assert not first.cache_path.exists()
    expected = first.search("label smoothing", k=2)
    built = first_embedder.documents_embedded
    first.search("encoder", k=2)
    assert first_embedder.documents_embedded == built > 0

    second, second_embedder = make_retriever()
    assert second.search("label smoothing", k=2) == expected
    assert second_embedder.documents_embedded == 0


def test_parallel_first_searches_build_one_complete_index(make_retriever) -> None:
    reference, reference_embedder = make_retriever(name="reference")
    expected = reference.search("label smoothing", k=2)

    retriever, embedder = make_retriever()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: retriever.search("label smoothing", k=2), range(8)))
    assert results == [expected] * 8
    assert embedder.documents_embedded == reference_embedder.documents_embedded


def test_cache_key_depends_on_pdf_model_and_chunking(make_retriever, pdf_path: Path) -> None:
    paths = {
        make_retriever()[0].cache_path,
        make_retriever(name="other")[0].cache_path,
        make_retriever(size=101)[0].cache_path,
        make_retriever(overlap=21)[0].cache_path,
    }
    pdf_path.write_bytes(pdf_path.read_bytes() + b"\n")
    paths.add(make_retriever()[0].cache_path)
    assert len(paths) == 5


def test_download_rejects_a_response_that_is_not_a_pdf(tmp_path: Path) -> None:
    page = tmp_path / "error.html"
    page.write_text("<html>not found</html>")
    target = tmp_path / "paper.pdf"
    with pytest.raises(ValueError, match="did not return a PDF"):
        retrieval.download_pdf(page.as_uri(), target)
    assert not target.exists()


def test_gemini_embedder_requests_one_vector_per_text(monkeypatch) -> None:
    """The HTTP layer is replaced, so the request built by the SDK can be inspected."""
    client = genai.Client(api_key="test-key", vertexai=False)
    sent = []

    def fake_request(http_method, path, request_dict, http_options=None):
        sent.append((path, request_dict))
        n = len(request_dict["requests"])
        body = {"embeddings": [{"values": [float(i), 1.0, 0.0]} for i in range(n)]}
        return types.HttpResponse(headers={}, body=json.dumps(body))

    monkeypatch.setattr(client._api_client, "request", fake_request)
    monkeypatch.setattr(retrieval, "EMBEDDING_BATCH_SIZE", 2)
    embedder = retrieval.GeminiEmbedder("T", client=client, dimension=3)

    vectors = embedder.embed_documents(["a", "b", "c"])
    np.testing.assert_array_equal(vectors, [[0, 1, 0], [1, 1, 0], [0, 1, 0]])
    assert embedder.embed_query("q").shape == (3,)

    assert [path for path, _ in sent] == ["models/gemini-embedding-2:batchEmbedContents"] * 3
    texts = [
        [r["content"]["parts"][0]["text"] for r in body["requests"]] for _, body in sent
    ]
    assert texts == [
        ["title: T | text: a", "title: T | text: b"],
        ["title: T | text: c"],
        ["task: search result | query: q"],
    ]
    assert all(r["outputDimensionality"] == 3 for _, body in sent for r in body["requests"])


def test_importing_the_agent_does_no_work() -> None:
    assert agent.get_retriever.cache_info().currsize == 0


def test_tool_rejects_an_empty_query() -> None:
    assert agent.search_paper("  ")["status"] == "error"


def test_agent_passes_retrieved_passages_to_the_model(make_retriever, monkeypatch) -> None:
    retriever, _ = make_retriever()
    monkeypatch.setattr(agent, "get_retriever", lambda: retriever)
    llm = ScriptedLlm(query="label smoothing perplexity", requests=[])
    # A clone keeps the model of the shared `root_agent` unchanged.
    runner = InMemoryRunner(agent.root_agent.clone(update={"model": llm}))

    events = asyncio.run(runner.run_debug("What does label smoothing do?", quiet=True))

    assert events[-1].content.parts[0].text == "stub reply"
    first, second = llm.requests
    assert "cite the page" in str(first.config.system_instruction)
    declaration = first.config.tools[0].function_declarations[0]
    assert declaration.name == "search_paper"
    response = second.contents[-1].parts[0].function_response.response
    assert response["status"] == "success"
    best = response["passages"][0]
    assert set(best) == {"pages", "score", "text"}
    assert "smoothing hurts perplexity" in best["text"]
