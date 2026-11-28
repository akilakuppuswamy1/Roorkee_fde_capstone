"""Versioned prompt and minimal-context rendering."""
import html
import json
from pathlib import Path

from src.orchestrator import TicketInput
from src.preprocessing.pipeline import process_ticket
from src.retrieval.contracts import RetrievalCandidate

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts/generation/answer_v1.txt"


def build_prompt(ticket: dict, evidence: tuple[RetrievalCandidate, ...]) -> tuple[str, str]:
    # Unknown input fields never enter the prompt (names, history and labels excluded).
    validated = TicketInput.model_validate(ticket, strict=True)
    system = PROMPT_PATH.read_text(encoding="utf-8")
    if not system.startswith("PROMPT_ID: GEN-01\nVERSION: 1.0\n"):
        raise ValueError("PROMPT_VERSION_INVALID")
    normalized = process_ticket({"subject": validated.subject, "body": validated.body})["output"]["normalized"]
    context = json.dumps({"subject": normalized["subject"], "body": normalized["description"]}, ensure_ascii=False)
    user = "<ticket>" + html.escape(context) + "</ticket>\n"
    for item in evidence:
        user += ('<evidence id="' + html.escape(item.evidence_id, quote=True) + '">'
                 + html.escape(item.passage_text) + "</evidence>\n")
    return system, user
