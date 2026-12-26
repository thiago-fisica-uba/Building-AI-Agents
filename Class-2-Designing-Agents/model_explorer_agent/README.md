# Model explorer agent

An agent built with Google's Agent Development Kit (ADK) that answers questions about language models: published specifications, memory needed to run them, current search results from the Hugging Face Hub, and example code. It combines three ways of giving tools to an agent.

| Kind of tool | Where it runs | Tools | File |
|---|---|---|---|
| Python function | In the process of the agent | `get_model_specs`, `compare_models`, `estimate_vram` | `tools/function_tools.py` |
| Model Context Protocol (MCP) | In a separate server process, over stdio | `search_hub_models`, `list_trending_models`, `get_server_info` | `tools/mcp_server.py` |
| Agent used as a tool | In a nested ADK run with its own instruction | `code_expert_agent` | `tools/sub_agents.py` |

```mermaid
flowchart LR
    U[User] <--> R[model_explorer_agent]
    R --> F[Python functions]
    R <-->|MCP over stdio| S[mcp_server.py]
    S -->|HTTPS| H[Hugging Face Hub API]
    R <-->|AgentTool| C[code_expert_agent]
```

## Design

A function is enough for a deterministic step that belongs to this agent. ADK derives the declaration sent to the model from its signature and docstring.

The Hub search is reusable by other applications, so it is an MCP server. `McpToolset` starts it as a subprocess, asks for its list of tools and forwards the calls. Only the network settings are passed to that process; the Gemini key is not. Each result carries its retrieval time. An HTTP error or a timeout is returned as a tool error, and a search without matches as an empty list.

Writing code needs a model and its own instruction, so it is delegated to a second agent. `AgentTool` returns the answer of that agent to the root agent, which keeps control of the conversation.

### Table of models

`tools/function_tools.py` holds nine models: Gemma 3 27B, Gemma 2 9B, Llama 3.3 70B, Llama 3.1 8B, DeepSeek R1, Qwen2.5 Coder 32B, Gemini 3.8 Flash, Gemini 2.5 Flash and Claude 3.7 Sonnet. Each entry has the URLs of the technical report, model card or provider page from which it was taken, and each score has its evaluation protocol. Scores measured with different protocols are marked as such in a comparison. Figures that the developer does not publish are left empty.

A lookup requires the alias, full name or identifier of a model, ignoring case and punctuation. A family name such as `gemma` returns an error with the possible models.

### Memory estimate

For $N$ parameters stored with $b$ bits each, the weights take $M_w = N b / 8$ bytes, and the memory suggested for inference is $M = 1.2\,M_w$, a [rule of thumb from EleutherAI](https://blog.eleuther.ai/transformer-math/). Results are given in GB ($10^9$ bytes) and GiB ($2^{30}$ bytes).

The weight term can be compared with Table 3 of the [Gemma 3 report](https://arxiv.org/abs/2503.19786) for the 27B model:

| Precision | $M_w$ (GB) | Report, weights (GB) | Report, weights and cache for 32,768 tokens (GB) |
|---|---|---|---|
| 16 bits | 54.86 | 54.0 | 72.7 |
| 8 bits | 27.43 | 27.4 | 46.1 |
| 4 bits | 13.71 | 14.1 | 32.8 |

The weights agree within 3%. The last column shows the limit of the factor 1.2: with 4-bit weights and a 32,768-token context, the total is 2.3 times the weights, because the key-value cache does not shrink with the precision of the weights.

## Running it

From the root of the repository, with Python 3.11 or later:

```bash
pip install "google-adk[mcp]" "mcp>=2" httpx
```

Create `Class-2-Designing-Agents/model_explorer_agent/.env` with a Gemini API key:

```
GOOGLE_API_KEY=<key>
```

Then start a chat in the terminal, or the web interface at http://localhost:8000:

```bash
adk run Class-2-Designing-Agents/model_explorer_agent
adk web Class-2-Designing-Agents
```

`adk web` takes the folder that contains the agents, not the agent itself. The tests need `pytest`, but neither a key nor network access:

```bash
python -m pytest tests/test_model_explorer.py
```

## Example queries

- "What is the context window of Gemma 3 27B, and how much memory do its weights need at 4 bits?"
- "Compare Llama 3.3 70B with DeepSeek R1."
- "Which models are trending on Hugging Face now?"
- "Search the Hub for coder models for text generation."
- "Write an example that runs Llama 3.1 8B with transformers."
