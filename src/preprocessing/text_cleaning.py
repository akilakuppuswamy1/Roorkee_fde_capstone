from __future__ import annotations

import re
from typing import Any


_WHITESPACE = re.compile(r"[^\S\r\n]+")
_LINE_ENDINGS = re.compile(r"\r\n?")
_MULTIPLE_BLANK_LINES = re.compile(r"\n{3,}")


def basic_normalize(value: Any) -> str:
    """Return a safe string while preserving technical text and punctuation."""
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = _LINE_ENDINGS.sub("\n", value)
    value = _WHITESPACE.sub(" ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = _MULTIPLE_BLANK_LINES.sub("\n\n", value)
    return value.strip()


def safe_text_cleanup(value: Any) -> str:
    """Conservative cleanup; it never removes URLs, code, errors, or identifiers."""
    return basic_normalize(value)


def optional_clean(value: Any, *, collapse_lines: bool = False) -> str:
    text = safe_text_cleanup(value)
    if collapse_lines:
        text = re.sub(r"\s*\n+\s*", " ", text)
    return text
