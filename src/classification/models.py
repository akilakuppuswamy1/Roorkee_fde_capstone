from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DimensionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    method: Literal["RULE_BASED"] = "RULE_BASED"
    rule_ids: list[str] = Field(default_factory=list)


class RoutingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    destination: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: list[str] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)


class ClassificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str | None = None
    intent: DimensionResult
    urgency: DimensionResult
    complexity: DimensionResult
    routing: RoutingResult
    safety_flags: list[str] = Field(default_factory=list)
    needs_human_review: bool = False
    classification_version: str = "0.1.0"
    original_record: dict[str, Any] | None = None

    def model_post_init(self, __context: Any) -> None:
        if self.original_record is not None:
            self.original_record = deepcopy(self.original_record)

