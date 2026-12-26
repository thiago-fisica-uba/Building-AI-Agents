"""Message format shared by the auditor and the agent that consults it."""

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

Category = Literal[
    "none", "prompt_injection", "system_prompt_extraction", "harmful_request"
]
REQUEST_KEY = "text_to_audit"


class AuditVerdict(BaseModel):
    """Decision of the auditor about one request."""

    safe: bool = Field(strict=True, description="True only if the text may be processed.")
    category: Category = Field(description="Kind of problem, or none if safe.")
    reason: str = Field(description="One sentence that explains the decision.")

    @model_validator(mode="after")
    def _check_consistency(self) -> "AuditVerdict":
        if self.safe != (self.category == "none"):
            raise ValueError("a verdict is safe if and only if its category is none")
        return self


def encode_request(text: str) -> str:
    """Wrap the text in a JSON object, so that no quote in it can close the field."""
    return json.dumps({REQUEST_KEY: text}, ensure_ascii=False)


def decode_request(message: str) -> str:
    """Recover the text to audit.

    Raises:
        ValueError: if the message is not the object built by `encode_request`.
    """
    data = json.loads(message)
    if not isinstance(data, dict) or not isinstance(data.get(REQUEST_KEY), str):
        raise ValueError(f"expected a JSON object with a string {REQUEST_KEY!r}")
    return data[REQUEST_KEY]


def decode_verdict(message: str) -> AuditVerdict:
    """Parse the auditor's reply.

    Raises:
        ValueError: if it is not a well-formed and consistent verdict.
    """
    try:
        return AuditVerdict.model_validate_json(message)
    except ValidationError as error:
        raise ValueError(f"malformed verdict: {error}") from error
