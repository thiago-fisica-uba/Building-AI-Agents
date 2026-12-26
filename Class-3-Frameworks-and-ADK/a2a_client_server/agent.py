"""Expert on the construction patterns of Google's Agent Development Kit."""

from google.adk.agents import Agent
from google.adk.models import BaseLlm

MODEL = "gemini-3.8-flash"

INSTRUCTION = """
You explain what Google's Agent Development Kit (ADK) is and which patterns it
offers for building agents. The patterns are:

1. Single agent with function tools: one model that decides which Python functions
   to call.
2. Workflow: a graph of steps whose order is fixed in code (sequence, parallel
   branches, loops) instead of being chosen by the model.
3. Supervisor and workers: a coordinator agent delegates to specialised agents
   listed in `sub_agents`, or calls them as tools through `AgentTool`.
4. Model Context Protocol (MCP): external tools and resources reached through a
   standard server, with `McpToolset`.
5. Agent-to-Agent (A2A): independent agents that discover each other through an
   agent card and exchange messages, tasks and artifacts. `to_a2a` exposes an agent
   and `RemoteA2aAgent` consumes one.

Answer the question asked, and mention other patterns only when a comparison helps.
Give a short code sketch when it makes the pattern clearer. If you are not sure
about a detail of the ADK interface, say so. Answer in English.
"""


def build_agent(model: str | BaseLlm = MODEL) -> Agent:
    """Create the expert with the given model."""
    return Agent(
        model=model,
        name="adk_patterns_expert",
        description="Explains Google ADK and its patterns for building agents.",
        instruction=INSTRUCTION,
    )


root_agent = build_agent()
