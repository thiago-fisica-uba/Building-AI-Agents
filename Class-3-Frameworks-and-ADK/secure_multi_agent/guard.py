"""Deterministic guard: no turn reaches the model without a favourable verdict."""

import asyncio
import logging

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_artifact_text, new_text_message
from a2a.types import Role, SendMessageRequest, TaskState
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins import BasePlugin
from google.genai import types

from .screening import redact_pii
from .verdict import AuditVerdict, decode_verdict, encode_request

logger = logging.getLogger(__name__)

AUDIT_TIMEOUT_S = 30.0
WITHHELD = "[Message withheld by the security check.]"
REFUSAL_UNAUDITED = (
    "The request was not processed because the security audit could not be completed."
)
REFUSAL_NOT_TEXT = "The request was not processed: only text messages can be audited."
REFUSAL_FLAGGED = "The request was not processed. Result of the security audit: {}."


class AuditError(RuntimeError):
    """The auditor did not deliver a usable verdict."""


async def request_audit(text: str, auditor_url: str, timeout_s: float) -> AuditVerdict:
    """Ask the auditor about `text` over A2A.

    Raises:
        AuditError: if the auditor is unreachable, exceeds the time limit, does not
            complete the task, or returns something other than one valid verdict.
    """
    try:
        message = new_text_message(encode_request(text), role=Role.ROLE_USER)
        async with (
            asyncio.timeout(timeout_s),
            httpx.AsyncClient(timeout=timeout_s) as http,
        ):
            client = await create_client(
                auditor_url, ClientConfig(streaming=False, httpx_client=http)
            )
            replies = [
                item
                async for item in client.send_message(
                    SendMessageRequest(message=message)
                )
            ]
        if len(replies) != 1 or not replies[0].HasField("task"):
            raise AuditError("the auditor did not return a task")
        task = replies[0].task
        if task.status.state != TaskState.TASK_STATE_COMPLETED:
            raise AuditError(f"task ended as {TaskState.Name(task.status.state)}")
        if len(task.artifacts) != 1:
            raise AuditError(f"expected one artifact, got {len(task.artifacts)}")
        return decode_verdict(get_artifact_text(task.artifacts[0]))
    except AuditError:
        raise
    except Exception as error:
        # The HTTP, JSON and protobuf layers have unrelated error types. Whatever the
        # cause, there is no verdict, and the caller must be able to refuse the turn.
        raise AuditError(f"{type(error).__name__}: {error}") from error


class AuditGuard(BasePlugin):
    """Audits each user message before it is stored, and gates the agent on the result.

    The plugin hook runs before the message enters the session. It stores the text
    that was audited, or a placeholder if the audit failed, so a rejected message is
    not read by the model in a later turn either. `require_clearance` is installed on
    the agent itself: if the agent runs without the plugin, no turn is cleared.
    """

    def __init__(self, auditor_url: str, timeout_s: float = AUDIT_TIMEOUT_S) -> None:
        super().__init__(name="audit_guard")
        self._auditor_url = auditor_url
        self._timeout_s = timeout_s
        # Refusal text per invocation, or None if the turn may proceed.
        self._decisions: dict[str, str | None] = {}

    async def _refusal_for(self, text: str) -> str | None:
        """Return why `text` must be refused, or None if the audit approves it."""
        try:
            verdict = await request_audit(text, self._auditor_url, self._timeout_s)
        except AuditError as error:
            logger.warning("Audit not completed: %s", error)
            return REFUSAL_UNAUDITED
        if verdict.safe:
            return None
        # The reason was written by a model that has read the hostile text, so it goes
        # to the log and not to the session.
        logger.warning("Request flagged (%s): %r", verdict.category, verdict.reason)
        return REFUSAL_FLAGGED.format(verdict.category.replace("_", " "))

    async def on_user_message_callback(
        self, *, invocation_context: InvocationContext, user_message: types.Content
    ) -> types.Content:
        """Replace the user message with exactly the text that passed the audit."""
        parts = user_message.parts or []
        if not parts or any(
            part.model_dump(exclude_none=True).keys() != {"text"} for part in parts
        ):
            text, refusal = "", REFUSAL_NOT_TEXT
        else:
            text = redact_pii("\n".join(part.text or "" for part in parts))
            refusal = await self._refusal_for(text)
        self._decisions[invocation_context.invocation_id] = refusal
        stored = text if refusal is None else WITHHELD
        return types.Content(role="user", parts=[types.Part(text=stored)])

    def require_clearance(
        self, callback_context: CallbackContext
    ) -> types.Content | None:
        """End the turn with a refusal unless it was cleared (before-agent callback)."""
        refusal = self._decisions.pop(callback_context.invocation_id, REFUSAL_UNAUDITED)
        if refusal is None:
            return None
        return types.Content(role="model", parts=[types.Part(text=refusal)])
