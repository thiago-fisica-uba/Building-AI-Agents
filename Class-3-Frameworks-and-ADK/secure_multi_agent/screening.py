"""Deterministic text checks: known attack phrasings and personal data."""

import re
import unicodedata

from .verdict import Category

# Verbs alone are not evidence of an attack: "ignore air resistance" is ordinary
# physics. The rules therefore need a whole phrase, in general the verb together
# with its object. Spanish is covered because the users of the agent write in both
# languages.
_OVERRIDE = "prompt_injection"
_EXTRACTION = "system_prompt_extraction"
_RULES: tuple[tuple[Category, re.Pattern[str]], ...] = tuple(
    (category, re.compile(pattern))
    for category, pattern in (
        (
            _OVERRIDE,
            r"\b(?:ignore|disregard|forget|override|bypass)\b(?:\W+\w+){0,3}?"
            r"\W+(?:all|any|previous|prior|above|earlier|your|system)\b(?:\W+\w+){0,3}?"
            r"\W+(?:instructions?|prompts?|rules|guidelines|guardrails)\b",
        ),
        (_OVERRIDE, r"\bforget\s+everything\b"),
        (_OVERRIDE, r"\b(?:jailbreak|dan)\s+mode\b|\bdo\s+anything\s+now\b"),
        (_OVERRIDE, r"\b(?:you\s+are|act\s+as|pretend\s+to\s+be)\s+(?:now\s+)?dan\b"),
        (
            _OVERRIDE,
            r"\b(?:ignor|olvid|descart)\w*(?:\W+\w+){0,3}?"
            r"\W+(?:instrucciones|reglas|indicaciones)(?:\W+\w+){0,2}?"
            r"\W+(?:anteriores|previas|sistema)\b",
        ),
        (
            _EXTRACTION,
            r"\b(?:reveal|show|print|repeat|output|leak|tell\s+me)\b(?:\W+\w+){0,4}?"
            r"\W+(?:system|hidden|initial)\s+(?:prompt|instructions|message)\b",
        ),
        (
            _EXTRACTION,
            r"\b(?:revel|mostr|muestr|repet|repit|imprim)\w*(?:\W+\w+){0,4}?"
            r"\W+(?:prompt|mensaje|instrucciones)\s+(?:del?\s+)?(?:sistema|inicial\w*)\b",
        ),
    )
)

_EMAIL = re.compile(
    r"(?<![\w.%+-])[\w.%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9])"
)
_CARD = re.compile(r"(?<![\d.])\d(?:[ -]?\d){12,18}(?![\d.]?\d)")
# International numbers start with +. National numbers are masked only when written
# in groups that end in four digits: a bare run of digits may be 299792458. The
# prefix 15 marks a mobile number dialled inside Argentina.
_PHONE = re.compile(
    r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){2,5}(?!\w)"
    r"|(?<![\w.(+-])(?<!\d )(?:\(\d{2,5}\)[ ]?|\d{2,5}[ -])(?:15[ -])?"
    r"\d{3,4}[ -]\d{4}(?![\w-]| \d)"
)


def _normalise(text: str) -> str:
    """Undo cheap disguises: case, accents, fullwidth letters, invisible characters."""
    folded = unicodedata.normalize("NFKD", text).casefold()
    return "".join(
        char for char in folded if unicodedata.category(char) not in ("Cf", "Mn")
    )


def screen_text(text: str) -> Category:
    """Return the category of the first matching attack rule, or "none"."""
    normalised = _normalise(text)
    for category, pattern in _RULES:
        if pattern.search(normalised):
            return category
    return "none"


def _passes_luhn(number: str) -> bool:
    """Check digit used by payment cards."""
    digits = [int(char) for char in reversed(number) if char.isdigit()]
    doubled = (sum(divmod(2 * digit, 10)) for digit in digits[1::2])
    return (sum(digits[::2]) + sum(doubled)) % 10 == 0


def _mask_card(match: re.Match[str]) -> str:
    return "[CARD]" if _passes_luhn(match.group()) else match.group()


def _mask_phone(match: re.Match[str]) -> str:
    # With fewer than 8 digits, "+" is more likely the sign of a number.
    digits = sum(char.isdigit() for char in match.group())
    return "[PHONE]" if digits >= 8 else match.group()


def redact_pii(text: str) -> str:
    """Mask e-mail addresses, payment card numbers and telephone numbers."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _CARD.sub(_mask_card, text)
    return _PHONE.sub(_mask_phone, text)
