"""Two ways of consuming the same A2A server: the A2A SDK and an ADK remote agent.

Run from the parent folder with `python -m a2a_client_server.client "question"`.
"""

import argparse
import asyncio

import httpx
from a2a.client import A2ACardResolver, A2AClientError, ClientConfig, create_client
from a2a.helpers import get_artifact_text, get_message_text, new_text_message
from a2a.types import AgentCard, Role, SendMessageRequest, TaskState
from google.adk.agents.remote_a2a_agent import (
    AGENT_CARD_WELL_KNOWN_PATH,
    RemoteA2aAgent,
)
from google.adk.runners import InMemoryRunner
from google.genai import types

SERVER_URL = "http://127.0.0.1:8002"
DEFAULT_QUESTION = "What is the supervisor and workers pattern in ADK?"
TIMEOUT_S = 120.0  # A model call can take much longer than the httpx default of 5 s.


class RemoteAgentError(RuntimeError):
    """The remote agent answered, but not with a completed task."""


async def fetch_card(url: str) -> AgentCard:
    """Download the agent card from its well-known path."""
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as http:
        return await A2ACardResolver(http, url).get_agent_card()


async def ask_with_sdk(card: AgentCard, question: str) -> str:
    """Send one question with the A2A SDK and return the text of the artifacts."""
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as http:
        config = ClientConfig(streaming=False, httpx_client=http)
        client = await create_client(card, config)
        request = SendMessageRequest(
            message=new_text_message(question, role=Role.ROLE_USER)
        )
        # Without streaming the server replies once, when the task has stopped.
        [response] = [item async for item in client.send_message(request)]

    task = response.task
    if task.status.state != TaskState.TASK_STATE_COMPLETED:
        detail = get_message_text(task.status.message) or "no detail given"
        raise RemoteAgentError(f"{TaskState.Name(task.status.state)}: {detail}")
    return "\n".join(get_artifact_text(artifact) for artifact in task.artifacts)


async def ask_with_adk(url: str, question: str) -> str:
    """Ask through `RemoteA2aAgent`, which makes the server look like a local agent.

    In a larger system this object would be one of the `sub_agents` of a coordinator.
    """
    remote = RemoteA2aAgent(
        name="remote_adk_expert",
        agent_card=f"{url}{AGENT_CARD_WELL_KNOWN_PATH}",
        timeout=TIMEOUT_S,
    )
    message = types.Content(role="user", parts=[types.Part(text=question)])
    answer = ""
    async with InMemoryRunner(agent=remote, app_name="a2a_client") as runner:
        session = await runner.session_service.create_session(
            app_name=runner.app_name, user_id="user"
        )
        async for event in runner.run_async(
            user_id="user", session_id=session.id, new_message=message
        ):
            # A remote failure arrives as an event, not as an exception.
            if event.error_message:
                raise RemoteAgentError(event.error_message)
            if event.is_final_response() and event.content:
                # The streamed copy of the answer is marked as thought; the event that
                # closes the artifact repeats the text unmarked.
                for part in event.content.parts or []:
                    if part.text and not part.thought:
                        answer += part.text
    return answer


async def run(url: str, question: str) -> None:
    """Show the agent card and the answer obtained with each client."""
    card = await fetch_card(url)
    print(f"Agent: {card.name}\n{card.description}")
    print(f"Endpoint: {card.supported_interfaces[0].url}")
    print(f"\nQuestion: {question}")
    print(f"\nAnswer through the A2A SDK:\n{await ask_with_sdk(card, question)}")
    print(f"\nAnswer through RemoteA2aAgent:\n{await ask_with_adk(url, question)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the ADK expert over A2A.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--url", default=SERVER_URL)
    args = parser.parse_args()
    try:
        asyncio.run(run(args.url, args.question))
    except (A2AClientError, RemoteAgentError) as error:
        raise SystemExit(f"The request to {args.url} failed: {error}") from error


if __name__ == "__main__":
    main()
