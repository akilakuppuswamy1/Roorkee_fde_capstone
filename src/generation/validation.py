"""Conservative extractive validation, never a semantic-hallucination certificate."""
import json
import re
from dataclasses import dataclass

from src.retrieval.contracts import RetrievalCandidate
from .contracts import ModelOutput

ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]*:chunk:[0-9]{4}"
MARKER = re.compile(r"\[(" + ID_PATTERN + r")\]")


class OutputRejected(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedOutput:
    output: ModelOutput
    evidence: tuple[RetrievalCandidate, ...]


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("DUPLICATE_JSON_KEY")
        data[key] = value
    return data


def _invalid_constant(value):
    raise ValueError("INVALID_JSON_CONSTANT")


def validate_output(raw: str, evidence: tuple[RetrievalCandidate, ...]) -> ValidatedOutput:
    try:
        if not isinstance(raw, str) or len(raw) > 32000:
            raise ValueError("OUTPUT_SIZE")
        parsed = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)
        output = ModelOutput.model_validate(parsed, strict=True)
    except Exception:
        raise OutputRejected("INVALID_OUTPUT_SCHEMA") from None
    if output.status != "answer":
        if output.answer != "" or output.citations:
            raise OutputRejected("INVALID_ABSTENTION_SCHEMA")
        return ValidatedOutput(output, ())
    if not output.answer.strip() or not output.citations:
        raise OutputRejected("EMPTY_OR_UNCITED_ANSWER")
    supplied = {e.evidence_id: e for e in evidence}
    if len(supplied) != len(evidence):
        raise OutputRejected("INVALID_SUPPLIED_EVIDENCE")
    if len(set(output.citations)) != len(output.citations):
        raise OutputRejected("DUPLICATE_CITATION")
    if any(not re.fullmatch(ID_PATTERN, c) or c not in supplied for c in output.citations):
        raise OutputRejected("INVALID_CITATION")
    markers = list(MARKER.finditer(output.answer))
    if list(dict.fromkeys(m.group(1) for m in markers)) != output.citations:
        raise OutputRejected("CITATION_MARKER_MISMATCH")
    position = 0
    for marker in markers:
        sentence = output.answer[position:marker.start()].strip()
        if (not sentence or sentence[-1] not in ".!?"
                or "[" in sentence or "]" in sentence
                or len(re.split(r"(?<=[.!?])\s+", sentence)) != 1):
            raise OutputRejected("MISSING_OR_MALFORMED_SENTENCE_CITATION")
        passage = supplied[marker.group(1)].passage_text
        # Match a complete source sentence. Mere words/numbers in the passage
        # cannot legitimize a changed claim or an arbitrary cited paraphrase.
        pattern = r"(?:\A|(?<=[.!?\n])\s+)" + re.escape(sentence) + r"(?=\s|\Z)"
        if not re.search(pattern, passage):
            raise OutputRejected("UNSUPPORTED_CLAIM")
        position = marker.end()
    if not markers or output.answer[position:].strip():
        raise OutputRejected("UNCITED_CONTENT")
    return ValidatedOutput(output, tuple(supplied[c] for c in output.citations))
