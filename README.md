# Building AI Agents

Coursework from *Construyendo Agentes de Inteligencia Artificial* (Building Artificial Intelligence Agents), a 15-hour course of
the 39th Escuela de Ciencias Informáticas (ECI 2026), Departamento de Computación, Facultad de Ciencias Exactas y Naturales,
Universidad de Buenos Aires (FCEN–UBA), 27 to 31 July 2026.

The repository follows the five classes of the course, from prompting a language model to evaluating a system of several
agents. Each class has solved notebooks and one or more agents built with Google's Agent Development
Kit (ADK), the Model Context Protocol (MCP) and the Agent-to-Agent protocol (A2A).

Author: Thiago Corte.

## Contents

### Notebooks

| Class | Notebook | Contents |
|---|---|---|
| 1 | [Prompt engineering](Class-1-Fundamentals-and-Prompting/prompt_engineering.ipynb) | Nine solved exercises: specificity, validated JSON output, grounding on a PDF with checked quotations, staged reflection, system roles, zero-shot and few-shot, images, chain of thought, and a ReAct loop with tools |
| 2 | [Generation parameters and context window](Class-2-Designing-Agents/generation_parameters_and_context.ipynb) | Temperature, top-k and top-p implemented in NumPy and tested; sampling of a character model; stop sequences; token counts; needle-in-a-haystack test |
| 3 | [Prompt security](Class-3-Frameworks-and-ADK/prompt_security.ipynb) | Direct and indirect prompt injection, isolation of untrusted text, definition and measurement of the success of an attack |
| 4 | [RAG from scratch](Class-4-RAG-and-Fine-Tuning/01_rag_from_scratch.ipynb) | Embeddings, Euclidean distance and cosine similarity, exact search with FAISS, grounded prompt, questions without an answer |
| 4 | [Multimodal and advanced RAG](Class-4-RAG-and-Fine-Tuning/02_multimodal_and_advanced_rag.ipynb) | Ingestion and chunking of a paper, retrieval metrics on a labelled question set, images, query rewriting, re-ranking and rank fusion |
| 4 | [Guardrails and personal data](Class-4-RAG-and-Fine-Tuning/03_guardrails_and_pii.ipynb) | Masking of personal data with measured precision and recall, safety settings of the API, classification of blocked responses |
| 4 | [Fine-tuning with QLoRA](Class-4-RAG-and-Fine-Tuning/04_qlora_fine_tuning.ipynb) | Low-rank updates against the Eckart–Young bound, 4-bit quantisation, memory estimate, supervised fine-tuning of Gemma 2B |
| 5 | [Evaluation of agents](Class-5-Evaluation/agent_evaluation.ipynb) | Trajectory and response metrics, repeated runs and confidence intervals, language models as judges, canary deployment |

### Agents

| Class | Agent | What it does |
|---|---|---|
| 1 | [Course assistant](Class-1-Fundamentals-and-Prompting/course_assistant_agent) | Voice assistant that answers questions about the course |
| 2 | [Model explorer](Class-2-Designing-Agents/model_explorer_agent) | Compares language models with Python functions, an MCP server and a sub-agent used as a tool |
| 3 | [Photon converter](Class-3-Frameworks-and-ADK/a2a_hello_world) | Minimal A2A server and client, without a language model |
| 3 | [A2A client and server](Class-3-Frameworks-and-ADK/a2a_client_server) | An ADK agent exposed over A2A and consumed by two clients |
| 3 | [Audited assistant](Class-3-Frameworks-and-ADK/secure_multi_agent) | A research agent whose messages must first be approved by a security agent |
| 4 | [Paper assistant](Class-4-RAG-and-Fine-Tuning/rag_agent) | Answers questions about "Attention Is All You Need" from retrieved passages, with page citations |
| 5 | [Laboratory assistant](Class-5-Evaluation/lab_assistant) | Coordinator with two specialised agents, used as the system under evaluation |

## Main results

These numbers were computed locally in the notebooks and do not depend on a hosted model.

- **Sampling (class 2).** The order of the operations matters: applying the temperature before or after top-p changes the set of
  candidate tokens in 75 % of 2000 random cases.
- **Retrieval (class 4).** On 24 questions about a paper, the mean reciprocal rank is 0.64 for BM25, 0.60 for latent semantic
  analysis and 0.66 for their fusion. The difference is smaller than its uncertainty, so this set does not show that fusion is better.
- **Personal data (class 4).** Rules that use the context raise the precision on the test notes from 7/33 to 15/17 and the recall from
  7/20 to 15/20 compared with three simple regular expressions. The simple rules hide more personal characters, because
  they also hide much that is not personal.
- **Quantisation (class 4).** For normally distributed weights in blocks of 64, the rms error of the 4-bit NF4 format is 9.2 % of the standard
  deviation, against 10.8 % for a uniform grid.
- **Evaluation (class 5).** Trajectory and response metrics detect different faults, and ROUGE-1 accepts answers with a wrong number.

## Running the code

The code was run with Python 3.13 and the package versions in [requirements.txt](requirements.txt).

```
pip install -r requirements.txt
jupyter lab
```

The class 5 notebook uses the evaluation module of ADK, which needs an older version of `google-genai`. It has its own environment,
described in [its README](Class-5-Evaluation/lab_assistant/README.md). The GPU cells of the fine-tuning notebook install their own packages.

**Model calls.** The cells that query Gemini or Llama, or that need a GPU, are tagged `requires-api` or `requires-gpu` and are saved without output. To run
them, define `GEMINI_API_KEY` (and `HF_TOKEN` for the Llama and Gemma weights) in the environment, in a `.env` file or in the Colab secrets. All other cells
are saved with their output. The agents read `GOOGLE_API_KEY` from a `.env` file in their folder; each one has a README with the commands and
example queries.

**Tests.** They need no key. The language model is replaced by a scripted one, so they check the code around the model and not the quality of
its answers.

```
pytest tests
```

## Credits

The course was taught by Leticia L. Rodriguez. The exercise statements and the starting examples come from the
[course material](https://github.com/letyrodridc/eci-2026-agentes-ia). The literature is cited in each notebook.
