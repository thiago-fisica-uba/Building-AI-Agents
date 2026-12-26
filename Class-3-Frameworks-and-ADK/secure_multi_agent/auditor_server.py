"""Expose the security auditor as an A2A server.

Run from the parent folder with `python -m secure_multi_agent.auditor_server`.
"""

import argparse
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from google.adk.a2a.utils.agent_to_a2a import to_a2a

from .auditor import build_auditor

HOST = "127.0.0.1"
PORT = 8001


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the security auditor over A2A.")
    parser.add_argument("--port", type=int, default=PORT)
    port = parser.parse_args().port

    load_dotenv(Path(__file__).with_name(".env"))
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY is not set (environment or .env file).")
    app = to_a2a(build_auditor(), host=HOST, port=port)
    uvicorn.run(app, host=HOST, port=port)


if __name__ == "__main__":
    main()
