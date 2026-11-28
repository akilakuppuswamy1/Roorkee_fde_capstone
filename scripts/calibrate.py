"""Re-derive the two thresholds from DEVELOPMENT data only and print the evidence.

    python scripts/calibrate.py

1. Intent confidence threshold: chosen automatically at start-up (see
   src/pipeline/classify.py); printed here with its calibration table.
2. Retrieval threshold (config/pipeline.json -> retrieval_min_score): sweep of
   BM25 top-1 scores on answerable development tickets. We keep the lowest
   score at which recall of the correct article stays >= 0.83; the sweep shows
   BM25 score does not separate answerable from unanswerable tickets, so the
   threshold only removes clearly off-topic matches.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.classify import TicketClassifier  # noqa: E402
from src.pipeline.route import ALWAYS_ESCALATE  # noqa: E402
from src.retrieval.retriever import Retriever  # noqa: E402

dev = json.loads((ROOT / "data/raw/development_tickets.json").read_text(encoding="utf-8"))
docs = json.loads((ROOT / "data/raw/documentation.json").read_text(encoding="utf-8"))
c = TicketClassifier(ROOT / "data/raw/development_tickets.json")
print("intent threshold:", c.intent_threshold, "temperature:", c.calibration["intent"]["temperature"])
for row in c.calibration_table():
    print("  ", row)
R = Retriever(docs, threshold=None)
rows = []
for r in dev:
    if r["labels"]["intent"] in ALWAYS_ESCALATE:
        continue
    cand = R.retrieve((r["subject"] or "") + "\n" + r["body"]).candidates
    rows.append((cand[0].score if cand else 0.0, r["labels"]["answerable_from_docs"],
                 bool(cand) and cand[0].source_document_id in r["labels"]["expected_doc_ids"]))
n_ans = sum(1 for _, a, _ in rows if a)
n_un = len(rows) - n_ans
print("\nthreshold  recall_correct_article  false_support_rate")
for thr in [6, 8, 10, 12, 14, 16, 18, 20]:
    q = [x for x in rows if x[0] >= thr]
    rec = sum(1 for s, a, ok in q if a and ok) / n_ans
    fs = sum(1 for s, a, ok in q if not a) / n_un
    print(f"{thr:>9}  {rec:>22.3f}  {fs:>18.3f}")
