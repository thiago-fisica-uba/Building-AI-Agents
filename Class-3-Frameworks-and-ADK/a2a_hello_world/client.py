"""Client for the photon converter: blocking call, streaming call, two-turn task.

Run from the parent folder with `python -m a2a_hello_world.client "532 nm"`.
"""

import argparse
import asyncio
from collections.abc import AsyncIterator

from a2a.client import (
    AgentCardResolutionError,
    Client,
    ClientConfig,
    create_client,
)
from a2a.helpers import get_artifact_text, get_message_text, new_text_message
from a2a.types import Role, SendMessageRequest, StreamResponse, Task, TaskState

SERVER_URL = "http://127.0.0.1:8010"


def user_request(text: str, task: Task | None = None) -> SendMessageRequest:
    """Build a message; giving `task` continues that task instead of opening one."""
    message = new_text_message(
        text,
        role=Role.ROLE_USER,
        task_id=task.id if task else None,
        context_id=task.context_id if task else None,
    )
    return SendMessageRequest(message=message)


async def send_blocking(client: Client, text: str, task: Task | None = None) -> Task:
    """Send a message and return the task once it has stopped.

    The client must have been created with `streaming=False`.
    """
    responses = [item async for item in client.send_message(user_request(text, task))]
    if len(responses) != 1 or not responses[0].HasField("task"):
        raise RuntimeError("expected exactly one task in the reply")
    return responses[0].task


async def send_streaming(client: Client, text: str) -> AsyncIterator[StreamResponse]:
    """Send a message and yield each event as the server publishes it."""
    async for event in client.send_message(user_request(text)):
        yield event


def describe_event(event: StreamResponse) -> str:
    """Summarise a stream event in one line."""
    kind = event.WhichOneof("payload")
    if kind == "task":
        return f"task       {TaskState.Name(event.task.status.state)}"
    if kind == "status_update":
        return f"status     {TaskState.Name(event.status_update.status.state)}"
    if kind == "artifact_update":
        artifact = event.artifact_update.artifact
        content = get_artifact_text(artifact).strip() or "(structured data)"
        return f"artifact   {artifact.name}: {content}"
    return f"message    {get_message_text(event.message)}"


def describe_task(task: Task) -> str:
    """Summarise a stopped task: its state, status message and text artifacts."""
    lines = [f"state: {TaskState.Name(task.status.state)}"]
    if task.status.HasField("message"):
        lines.append(f"agent: {get_message_text(task.status.message)}")
    lines += [text for item in task.artifacts if (text := get_artifact_text(item))]
    return "\n".join(line.rstrip() for line in lines)


async def run(url: str, query: str) -> None:
    """Exercise the three interaction patterns against the server at `url`."""
    blocking = await create_client(url, ClientConfig(streaming=False))
    streaming = await create_client(url, ClientConfig(streaming=True))
    async with blocking, streaming:
        print(f"Blocking call: {query}")
        print(describe_task(await send_blocking(blocking, query)))

        print(f"\nStreaming call: {query}")
        async for event in send_streaming(streaming, query):
            print(describe_event(event))

        print("\nTwo-turn task: 500, then THz")
        first = await send_blocking(blocking, "500")
        print(describe_task(first))
        print(describe_task(await send_blocking(blocking, "THz", first)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the photon converter.")
    parser.add_argument("query", nargs="?", default="532 nm")
    parser.add_argument("--url", default=SERVER_URL)
    args = parser.parse_args()
    try:
        asyncio.run(run(args.url, args.query))
    except AgentCardResolutionError as error:
        raise SystemExit(f"No agent card at {args.url}: {error}") from error


if __name__ == "__main__":
    main()
