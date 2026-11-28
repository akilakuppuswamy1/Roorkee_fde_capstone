"""The single retrieval relevance threshold.

``RETRIEVAL_MIN_SCORE`` is the ONLY place the frozen value lives. It is set
from the development-only calibration record (see
``outputs/reports/stage_5_4_slice_2_retrieval/``) and must never be edited by
hand or after looking at validation or hidden data. ``None`` means "not
calibrated": the retriever then fails closed and returns no evidence.
"""

from __future__ import annotations

from typing import Optional

# Frozen 2026-11-21 from calibration_record.json (development data only;
# development_tickets.json sha256 5a0d8912...; 7/143 false support = 4.90%).
RETRIEVAL_MIN_SCORE: Optional[float] = 28.58
