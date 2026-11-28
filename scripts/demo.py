"""Readable walk-through of the pipeline on a few tickets (for demonstrations).

    python scripts/demo.py tests/fixtures/four_channels.json
    python scripts/demo.py data/raw/validation_tickets.json VAL-0004 VAL-0043
"""
import json
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.env import load_dotenv  # noqa: E402

load_dotenv()
from src.pipeline.pipeline import SupportPipeline  # noqa: E402


def show(r, rec):
    line = "=" * 78
    print(line)
    text = ""
    if isinstance(rec, dict):
        text = " | ".join(str(rec.get(k)) for k in ("subject", "title", "body", "message", "content") if rec.get(k))
    print(f"TICKET {r['ticket_id']}   channel: {r['channel']}")
    print(textwrap.fill("  " + (text or repr(rec)), 78, subsequent_indent="  "))
    print(f"\nCLASSIFIED  intent={r.get('intent')} (confidence {r.get('intent_confidence')})  urgency={r.get('urgency')}")
    if r.get("evidence"):
        print("RETRIEVED   " + ", ".join(f"{e['doc_id']} ({e['score']})" for e in r["evidence"][:3]))
    for c in r.get("guardrail_checks", []):
        if not c["passed"]:
            print(f"GUARDRAIL   {c['check']} FIRED -> {c['detail']}")
    print(f"\nDECISION    {r['route'].upper()}  [{r['rule']}]")
    print(textwrap.fill("  " + r["reason"], 78, subsequent_indent="  "))
    if r.get("response"):
        print("\nREPLY SENT (mode: " + str(r.get("generation_mode")) + ")")
        for para in r["response"].split("\n\n"):
            print(textwrap.fill("  " + para, 78, subsequent_indent="  "))
        print("CITATIONS   " + ", ".join(c["doc_id"] for c in r["citations"]))
    elif r.get("escalation_package"):
        p = r["escalation_package"]
        print(f"\nHANDED TO   queue={p['suggested_queue']}")
        print(textwrap.fill("  summary: " + p["summary"], 78, subsequent_indent="  "))
    print()


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "tests/fixtures/four_channels.json")
    wanted = set(sys.argv[2:])
    records = json.loads(path.read_text(encoding="utf-8"))
    pipe = SupportPipeline(Path(tempfile.mkdtemp()), run_id="DEMO")
    for i, rec in enumerate(records):
        if wanted and not (isinstance(rec, dict) and rec.get("ticket_id") in wanted):
            continue
        show(pipe.process(rec, i), rec)


if __name__ == "__main__":
    main()
