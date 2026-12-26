"""Research assistant that acts only on requests approved by the security auditor."""

import os

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import BaseLlm

from .guard import AUDIT_TIMEOUT_S, AuditGuard

MODEL = "gemini-3.8-flash"
DEFAULT_AUDITOR_URL = "http://127.0.0.1:8001"

INSTRUCTION = """
You are a research assistant. Help the user to understand a topic, compare sources
and plan an investigation. Separate established results from open questions, state
how certain you are, and never invent a reference: if you do not remember one
exactly, describe what to search for instead. Marks such as [EMAIL] or [PHONE] stand
for personal data removed from the request; do not ask for the original. Answer in
English.
"""


def build_app(
    model: str | BaseLlm = MODEL,
    auditor_url: str = DEFAULT_AUDITOR_URL,
    audit_timeout_s: float = AUDIT_TIMEOUT_S,
) -> App:
    """Create the researcher together with the guard that audits its requests."""
    guard = AuditGuard(auditor_url, audit_timeout_s)
    researcher = Agent(
        model=model,
        name="researcher",
        description="Research assistant whose requests are audited over A2A.",
        instruction=INSTRUCTION,
        before_agent_callback=guard.require_clearance,
    )
    return App(name="secure_multi_agent", root_agent=researcher, plugins=[guard])


# The ADK command line prefers `app`, which carries the guard, over `root_agent`.
app = build_app(auditor_url=os.environ.get("AUDITOR_URL", DEFAULT_AUDITOR_URL))
root_agent = app.root_agent
