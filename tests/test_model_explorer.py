"""Tests of the model explorer agent (class 2). They need neither network nor API key.

The Hugging Face Hub is replaced by a local HTTP server and the language model by
`ScriptedModel`, a stub that emits prepared function calls. The MCP server, the ADK
toolset and the ADK runner are the real ones.
"""

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver.exceptions import ToolError

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "Class-2-Designing-Agents")
)

from model_explorer_agent import agent as agent_module  # noqa: E402
from model_explorer_agent.tools import function_tools, mcp_server, sub_agents  # noqa: E402
from model_explorer_agent.tools.function_tools import (  # noqa: E402
    MODEL_SPECS,
    compare_models,
    estimate_vram,
    get_model_specs,
)

# Two made-up repositories with the field names of the Hub API.
HUB_ENTRIES = [
    {
        "id": "example-org/stub-model-a",
        "pipeline_tag": "text-generation",
        "likes": 12,
        "downloads": 340,
        "trendingScore": 5,
        "createdAt": "2026-01-01T00:00:00.000Z",
    },
    {"id": "example-org/stub-model-b"},
]


# --- Function tools ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "alias"),
    [
        ("gemma-3-27b", "gemma-3-27b"),
        ("Gemma 3 27B Instruct", "gemma-3-27b"),
        (" google/gemma-3-27b-it ", "gemma-3-27b"),
        ("Llama 3.3 70B", "llama-3.3-70b"),
        ("DeepSeek-R1", "deepseek-r1"),
        ("claude-3-7-sonnet", "claude-3.7-sonnet"),
        ("Qwen 2.5 Coder 32B", "qwen2.5-coder-32b"),
    ],
)
def test_lookup_accepts_spelling_variants(name, alias):
    result = get_model_specs(name)
    assert result["status"] == "success"
    assert result["model"]["alias"] == alias


def test_ambiguous_name_is_an_error_with_candidates():
    result = get_model_specs("gemma")
    assert result["status"] == "error"
    assert result["candidates"] == ["gemma-3-27b", "gemma-2-9b"]


@pytest.mark.parametrize("name", ["", "   ", "-", "gemma-3-27b-turbo", "mistral"])
def test_unknown_name_matches_nothing(name):
    result = get_model_specs(name)
    assert result["status"] == "error"
    assert result["candidates"] == []
    assert len(result["available_models"]) == len(MODEL_SPECS)


def test_no_name_identifies_two_models():
    names = [name for spec in MODEL_SPECS for name in function_tools._accepted_names(spec)]
    assert len(names) == len(set(names))


def test_every_entry_and_score_has_a_source():
    for spec in MODEL_SPECS:
        assert spec.sources
        assert (spec.parameters_billions is not None) == spec.open_weights
        for url in (*spec.sources, *(b.source for b in spec.benchmarks)):
            assert url.startswith("https://")


def test_comparison_reports_ratios_and_protocols():
    result = compare_models("gemma-3-27b", "llama-3.3-70b")
    assert result["status"] == "success"
    assert result["parameter_ratio"] == pytest.approx(27.43 / 70.55, abs=1e-3)
    assert result["context_window_ratio"] == 1.0
    same_protocol = {
        row["benchmark"]: row["same_protocol"] for row in result["shared_benchmarks"]
    }
    assert same_protocol == {"MMLU": False, "MMLU-Pro": False, "HumanEval": True}


def test_comparison_without_disclosed_parameters():
    result = compare_models("deepseek-r1", "gemini-3.8-flash")
    assert result["parameter_ratio"] is None
    assert "memory_estimates" not in result["second"]


def test_comparison_propagates_lookup_errors():
    result = compare_models("gemma", "nonexistent")
    assert result["status"] == "error"
    assert len(result["failed_lookups"]) == 2
    assert "first" not in result
    assert compare_models("gemma", "deepseek-r1")["status"] == "error"


def test_comparison_of_a_model_with_itself_is_an_error():
    assert compare_models("deepseek-r1", "DeepSeek R1")["status"] == "error"


def test_vram_formula_and_units():
    result = estimate_vram(70, 16)
    assert result["weights_gb"] == 140.0
    assert result["inference_gb"] == 168.0
    assert result["inference_gib"] == pytest.approx(168e9 / 2**30, abs=0.01)


@pytest.mark.parametrize(("bits", "published_gb"), [(16, 54.0), (8, 27.4), (4, 14.1)])
def test_weight_memory_agrees_with_gemma_3_report(bits, published_gb):
    """Table 3 of arXiv:2503.19786, 27B model: bf16, SFP8 and Int4 columns."""
    memory = get_model_specs("gemma-3-27b")["model"]["memory_estimates"][f"{bits}-bit"]
    assert memory["weights_gb"] == pytest.approx(published_gb, rel=0.03)


@pytest.mark.parametrize(
    ("parameters", "bits"),
    [(0, 16), (-7, 16), (float("nan"), 16), (float("inf"), 16), (7, 5), (7, 0)],
)
def test_vram_rejects_invalid_input(parameters, bits):
    assert estimate_vram(parameters, bits)["status"] == "error"


# --- MCP server -------------------------------------------------------------------


@pytest.fixture
def stub_hub(monkeypatch):
    """Local HTTP server in place of the Hub; yields the list of received queries."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            received.append((url.path, query))
            entries = [] if query.get("search") == "nothing" else HUB_ENTRIES
            body = json.dumps(entries).encode()
            self.send_response(503 if query.get("search") == "broken" else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield received
    server.shutdown()
    server.server_close()
    thread.join()


def test_mcp_server_over_stdio(stub_hub):
    """A plain MCP client starts the server process, lists its tools and calls them."""
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(agent_module.MCP_SERVER_PATH)],
        env={name: os.environ[name] for name in ("HF_ENDPOINT", "NO_PROXY")},
    )

    async def exchange():
        async with Client(parameters) as client:
            tools = {tool.name for tool in (await client.list_tools()).tools}
            search = await client.call_tool(
                "search_hub_models",
                {"query": "stub", "task": "text-generation", "limit": 2},
            )
            trending = await client.call_tool("list_trending_models", {})
            empty = await client.call_tool("search_hub_models", {"query": "nothing"})
            broken = await client.call_tool("search_hub_models", {"query": "broken"})
            blank = await client.call_tool("search_hub_models", {"query": "  "})
            too_many = await client.call_tool("list_trending_models", {"limit": 500})
            info = await client.call_tool("get_server_info", {})
            return tools, search, trending, empty, broken, blank, too_many, info

    tools, search, trending, empty, broken, blank, too_many, info = asyncio.run(exchange())

    assert tools == {"search_hub_models", "list_trending_models", "get_server_info"}
    assert not search.is_error
    first, second = search.structured_content["models"]
    assert (first["id"], first["likes"]) == ("example-org/stub-model-a", 12)
    assert second["likes"] is None
    assert not trending.is_error
    assert not empty.is_error and empty.structured_content["models"] == []
    assert broken.is_error and "HTTP 503" in broken.content[0].text
    assert blank.is_error and too_many.is_error
    # The protocol identifies its versions by date.
    assert info.structured_content["protocol_version"].count("-") == 2

    path = "/api/models"
    assert stub_hub[0] == (
        path,
        {"search": "stub", "sort": "likes", "limit": "2", "pipeline_tag": "text-generation"},
    )
    assert stub_hub[1] == (path, {"sort": "trendingScore", "limit": "5"})
    assert len(stub_hub) == 4  # the two invalid calls never reach the Hub


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        (httpx.ConnectTimeout("stub"), "did not answer"),
        (httpx.ConnectError("stub"), "could not be reached"),
        (httpx.Response(200, text="<html>"), "not valid JSON"),
        (httpx.Response(200, json={"error": "stub"}), "not a list of models"),
    ],
)
def test_hub_failures_become_tool_errors(monkeypatch, behaviour, message):
    def respond(request):
        if isinstance(behaviour, Exception):
            raise behaviour
        return behaviour

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        mcp_server.httpx,
        "AsyncClient",
        lambda **options: real_client(transport=httpx.MockTransport(respond), **options),
    )
    with pytest.raises(ToolError, match=message):
        asyncio.run(mcp_server.list_trending_models())


# --- Agent ------------------------------------------------------------------------


class ScriptedModel(BaseLlm):
    """Stub model: returns the prepared contents in order and records the requests."""

    model: str = "scripted-stub"
    script: list[types.Content]
    requests: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request)
        yield LlmResponse(content=self.script[len(self.requests) - 1])


def _calls(*calls):
    return types.Content(
        role="model",
        parts=[
            types.Part(function_call=types.FunctionCall(name=name, args=arguments))
            for name, arguments in calls
        ],
    )


def _text(text):
    return types.Content(role="model", parts=[types.Part(text=text)])


def test_root_agent_is_built_with_the_three_kinds_of_tools():
    root = agent_module.root_agent
    assert root.name == "model_explorer_agent"
    assert [type(tool).__name__ for tool in root.tools] == [
        "function",
        "function",
        "function",
        "McpToolset",
        "AgentTool",
    ]


def test_api_key_is_not_forwarded_to_the_mcp_server(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "placeholder")
    toolset = agent_module.build_hub_toolset()
    assert "GOOGLE_API_KEY" not in toolset._connection_params.server_params.env


def test_full_turn_through_the_runner(stub_hub, monkeypatch):
    """One user message triggers a function tool, an MCP tool and the agent tool."""
    root_model = ScriptedModel(
        script=[
            _calls(
                ("get_model_specs", {"model_name": "gemma-2-9b"}),
                ("search_hub_models", {"query": "stub"}),
            ),
            _calls(
                ("search_hub_models", {"query": "broken"}),
                ("code_expert_agent", {"request": "google/gemma-2-9b-it, open weights"}),
            ),
            _text("scripted final text"),
        ],
        requests=[],
    )
    expert_model = ScriptedModel(script=[_text("scripted code")], requests=[])
    monkeypatch.setattr(sub_agents.code_expert_agent, "model", expert_model)
    toolset = agent_module.build_hub_toolset()
    tools = [
        toolset if type(tool).__name__ == "McpToolset" else tool
        for tool in agent_module.root_agent.tools
    ]
    root = agent_module.root_agent.clone(update={"model": root_model, "tools": tools})

    async def run_turn():
        runner = InMemoryRunner(agent=root, app_name="test_app")
        session = await runner.session_service.create_session(
            app_name="test_app", user_id="user"
        )
        try:
            return [
                event
                async for event in runner.run_async(
                    user_id="user",
                    session_id=session.id,
                    new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
                )
            ]
        finally:
            await runner.close()

    events = asyncio.run(run_turn())

    declared = {
        declaration.name
        for tool in root_model.requests[0].config.tools
        for declaration in tool.function_declarations
    }
    assert declared == {
        "get_model_specs",
        "compare_models",
        "estimate_vram",
        "search_hub_models",
        "list_trending_models",
        "get_server_info",
        "code_expert_agent",
    }

    responses = [r for event in events for r in event.get_function_responses()]
    assert [r.name for r in responses] == [
        "get_model_specs",
        "search_hub_models",
        "search_hub_models",
        "code_expert_agent",
    ]
    specs, found, broken, code = (r.response for r in responses)
    assert specs["model"]["context_window_tokens"] == 8192
    assert found["structuredContent"]["models"][0]["id"] == "example-org/stub-model-a"
    assert broken["isError"] is True
    assert code["result"] == "scripted code"
    assert events[-1].is_final_response()
    assert events[-1].content.parts[0].text == "scripted final text"

    request_to_expert = expert_model.requests[0].contents[-1].parts[0].text
    assert request_to_expert == "google/gemma-2-9b-it, open weights"
