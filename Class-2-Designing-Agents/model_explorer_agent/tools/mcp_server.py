"""MCP server that exposes the public Hugging Face Hub search over stdio.

The server is an independent process: any MCP client can start it and discover its
tools, and the agent in ../agent.py is one of them. The tools query the Hub at call time
and report a failed request as a tool error, never as an empty or invented list.

Run on its own with `python mcp_server.py`; it then waits for JSON-RPC messages on stdin.
"""

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from typing import Annotated, Any

import httpx
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

SERVER_NAME = "huggingface-hub-explorer"
# HF_ENDPOINT is the variable that huggingface_hub also uses to select a mirror.
HUB_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
# Shorter than the MCP timeout of the agent, so that a slow Hub surfaces as a tool error.
HTTP_TIMEOUT_S = 10.0
MAX_RESULTS = 20

# stdout carries the protocol; the server logs to stderr, and only from WARNING upwards.
mcp = MCPServer(SERVER_NAME, log_level="WARNING")


@dataclass
class HubModel:
    """Public metadata of one model repository. Fields absent on the Hub are None."""

    id: str
    url: str
    task: str | None
    likes: int | None
    downloads_last_30_days: int | None
    trending_score: float | None
    created_at: str | None


@dataclass
class HubListing:
    """Answer of the Hub to one query. An empty list means that nothing matched."""

    retrieved_at: str
    models: list[HubModel]


@dataclass
class ServerInfo:
    """Data of the running server and of the current connection."""

    name: str
    transport: str
    protocol_version: str | None
    mcp_sdk_version: str
    hub_endpoint: str


async def _query_hub(params: dict[str, Any]) -> HubListing:
    """Send one GET request to /api/models and keep the fields of interest.

    Raises:
        ToolError: if the Hub cannot be reached, is too slow, answers with an HTTP error
            or returns something that is not a list of models.
    """
    url = f"{HUB_ENDPOINT}/api/models"
    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT_S, follow_redirects=True
        ) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            entries = response.json()
    except httpx.TimeoutException as error:
        raise ToolError(f"The Hub did not answer within {HTTP_TIMEOUT_S:g} s.") from error
    except httpx.HTTPStatusError as error:
        raise ToolError(f"The Hub answered HTTP {error.response.status_code}.") from error
    except httpx.HTTPError as error:
        raise ToolError(f"The Hub could not be reached: {error}") from error
    except ValueError as error:
        raise ToolError("The answer of the Hub is not valid JSON.") from error

    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) and "id" in entry for entry in entries
    ):
        raise ToolError("The answer of the Hub is not a list of models.")

    return HubListing(
        retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        models=[
            HubModel(
                id=entry["id"],
                url=f"{HUB_ENDPOINT}/{entry['id']}",
                task=entry.get("pipeline_tag"),
                likes=entry.get("likes"),
                downloads_last_30_days=entry.get("downloads"),
                trending_score=entry.get("trendingScore"),
                created_at=entry.get("createdAt"),
            )
            for entry in entries
        ],
    )


@mcp.tool()
async def search_hub_models(
    query: str,
    task: str | None = None,
    limit: Annotated[int, Field(ge=1, le=MAX_RESULTS)] = 5,
) -> HubListing:
    """Search model repositories on the Hugging Face Hub, most liked first.

    Args:
        query: Text to look for in the repository names, for example 'gemma' or 'coder'.
        task: Optional Hub task used as a filter, for example 'text-generation',
            'image-text-to-text' or 'text-to-image'.
        limit: Maximum number of results, from 1 to 20.

    Returns:
        The time of the query and the matching models. The list is empty if nothing matched.
    """
    query = query.strip()
    if not query:
        raise ToolError("The query is empty.")
    params: dict[str, Any] = {"search": query, "sort": "likes", "limit": limit}
    if task is not None:
        params["pipeline_tag"] = task
    return await _query_hub(params)


@mcp.tool()
async def list_trending_models(
    limit: Annotated[int, Field(ge=1, le=MAX_RESULTS)] = 5,
) -> HubListing:
    """List the models with the highest trending score on the Hugging Face Hub now.

    Args:
        limit: Maximum number of results, from 1 to 20.

    Returns:
        The time of the query and the models, in decreasing order of trending score.
    """
    return await _query_hub({"sort": "trendingScore", "limit": limit})


@mcp.tool()
def get_server_info(ctx: Context) -> ServerInfo:
    """Describe this MCP server and the protocol version negotiated with the client."""
    return ServerInfo(
        name=SERVER_NAME,
        transport="stdio",
        protocol_version=ctx.protocol_version,
        mcp_sdk_version=version("mcp"),
        hub_endpoint=HUB_ENDPOINT,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
