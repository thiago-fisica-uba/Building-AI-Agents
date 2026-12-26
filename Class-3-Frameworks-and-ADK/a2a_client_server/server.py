"""Expose the ADK expert as an A2A server.

Run from the parent folder with `python -m a2a_client_server.server`.
"""

import argparse
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from google.adk.a2a.utils.agent_to_a2a import to_a2a

from .agent import root_agent

HOST = "127.0.0.1"
PORT = 8002


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the ADK expert over A2A.")
    parser.add_argument("--port", type=int, default=PORT)
    port = parser.parse_args().port

    load_dotenv(Path(__file__).with_name(".env"))
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY is not set (environment or .env file).")

    # The host and port given here are the ones advertised in the agent card.
    app = to_a2a(root_agent, host=HOST, port=port)
    uvicorn.run(app, host=HOST, port=port)


if __name__ == "__main__":
    main()
