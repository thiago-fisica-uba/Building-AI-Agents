# RAG agent for "Attention Is All You Need"

**Thiago Corte**

Building Artificial Intelligence Agents, ECI 2026, FCEN-UBA

An agent built with Google's Agent Development Kit (ADK) that answers questions about the
Transformer paper ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)) from passages
retrieved from its text, and cites the page of each claim.

## How it is built

```mermaid
flowchart LR
    U[User question] --> A[ADK agent<br/>gemini-3.8-flash]
    A -- search_paper --> Q[Query embedding<br/>gemini-embedding-2]
    Q --> F[(FAISS index)]
    F -- passages, pages, scores --> A
    A --> R[Answer with page citations]
    P[Paper, PDF] --> C[Chunks] --> E[Chunk embeddings] --> F
```

| File | Content |
|---|---|
| `agent.py` | `root_agent`, its instruction and the tool `search_paper` |
| `retrieval.py` | Text extraction, chunking, embedding, index and disk cache |
| `../../tests/test_rag_agent.py` | Offline tests |

**Chunking.** The text of all pages is joined and cut into windows of 1000 characters that share 200
with the next one, so any span of up to 200 characters appears whole in at least one window. Each
window keeps the page numbers it covers. Version 7 of the paper gives 50 windows.

**Embedding and search.** Vectors have 768 components and are scaled to unit length, so the inner
product computed by FAISS (`IndexFlatIP`, exact search) is the cosine similarity

$$ s(q, d) = \frac{q \cdot d}{\lVert q \rVert\,\lVert d \rVert}. $$

Documents and queries carry different prefixes, which is how `gemini-embedding-2` is told the
retrieval role of a text ([documentation](https://ai.google.dev/gemini-api/docs/embeddings)).

**Index cache.** The first query downloads the PDF from arXiv, embeds the chunks in batches and stores
the index in `data/`. Later runs read it from disk and embed only the query. The file name contains a
hash of the PDF content, the embedding model and the chunking parameters, so changing any of them
produces a new index.

**Tool.** `search_paper(query)` returns the four best passages with pages and scores. It does not call a
language model: the agent reads the passages, decides whether to search again, and writes the answer.
The instruction limits it to the retrieved text and tells it to treat passages as quoted material, not
as instructions.

## Running it

Python 3.11 or later is needed, and a Gemini API key.

```bash
pip install google-adk google-genai faiss-cpu numpy pypdf
```

Create `rag_agent/.env`:

```
GOOGLE_GENAI_USE_VERTEXAI=0
GOOGLE_API_KEY=<your key>
```

From `Class-4-RAG-and-Fine-Tuning/`:

```bash
adk run rag_agent     # terminal
adk web .             # browser, http://localhost:8000
```

Example queries:

- Which architecture does the paper propose in place of recurrent networks?
- Why are the dot products divided by the square root of the key dimension?
- What were the training cost and the BLEU score of the big model on English-to-German?
- Does the paper report results on image classification? (The paper does not; the agent should say so.)

## Tests

The tests need no key and no network. A TF-IDF embedder stands in for the embedding model and a scripted
stub for the chat model. They cover chunking, page numbers, ranking, the cache, the request sent to the
embedding endpoint and the ADK tool loop. They do not measure the quality of the generated answers.
From the repository root, with `pytest`, `scikit-learn` and `matplotlib` installed:

```bash
python -m pytest tests/test_rag_agent.py
```

## Limitations

- Retrieval works on extracted text. Figures are not indexed, and tables and equations lose their layout.
- Fixed windows ignore section boundaries, so a passage can begin in the middle of a sentence.
- The paper has about 40,000 characters and would fit in the context window of the model. Retrieval is
  used here to show the pattern; it pays off for collections that do not fit.
