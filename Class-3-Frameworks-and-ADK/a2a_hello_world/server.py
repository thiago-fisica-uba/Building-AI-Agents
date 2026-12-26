"""A2A server for the photon converter.

Run from the parent folder with `python -m a2a_hello_world.server`.
"""

import argparse

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from starlette.applications import Starlette

from .executor import PhotonExecutor

HOST = "127.0.0.1"
PORT = 8010


def build_agent_card(url: str) -> AgentCard:
    """Describe the agent, its endpoint and its only skill."""
    skill = AgentSkill(
        id="photon_conversion",
        name="Photon conversion",
        description=(
            "Given the wavelength, frequency or energy of a photon in vacuum, "
            "returns the other two quantities."
        ),
        tags=["physics", "optics", "units"],
        examples=["532 nm", "What is the wavelength of a 13.6 eV photon?"],
    )
    return AgentCard(
        name="Photon converter",
        description="Converts between photon wavelength, frequency and energy.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain", "application/json"],
        skills=[skill],
    )


def create_app(host: str = HOST, port: int = PORT) -> Starlette:
    """Build the ASGI application with the agent-card and JSON-RPC routes."""
    card = build_agent_card(f"http://{host}:{port}/")
    handler = DefaultRequestHandler(
        agent_executor=PhotonExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, rpc_url="/"),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the photon converter over A2A.")
    parser.add_argument("--port", type=int, default=PORT)
    port = parser.parse_args().port
    uvicorn.run(create_app(HOST, port), host=HOST, port=port)


if __name__ == "__main__":
    main()
