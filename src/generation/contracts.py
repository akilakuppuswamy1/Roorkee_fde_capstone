"""In-memory generation contracts; no customer sending or persistence."""
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "GEN-01 v1.0"
DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct"


class Provider(Protocol):
    model_id: str

    def complete(self, system: str, user: str) -> str: ...


class ProviderFailure(Exception):
    """Only fixed category codes may cross the adapter boundary."""
    def __init__(self, category: Literal[
        "CREDENTIALS_MISSING", "CONFIGURATION_INVALID", "TIMEOUT", "RATE_LIMITED",
        "NETWORK_ERROR", "HTTP_ERROR", "PROVIDER_ERROR", "INVALID_PROVIDER_OUTPUT",
        "MODEL_MISMATCH",
    ]):
        allowed = {"CREDENTIALS_MISSING", "CONFIGURATION_INVALID", "TIMEOUT", "RATE_LIMITED",
                   "NETWORK_ERROR", "HTTP_ERROR", "PROVIDER_ERROR", "INVALID_PROVIDER_OUTPUT",
                   "MODEL_MISMATCH"}
        self.category = category if category in allowed else "INVALID_PROVIDER_OUTPUT"
        super().__init__(self.category)


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answer", "abstain", "conflict"]
    answer: str
    citations: list[str]


class GenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    ticket_id: str | None = None
    generation_status: Literal["GENERATED", "ABSTAINED", "BLOCKED", "FAILED"]
    response_text: str | None = None
    citations: list[str] = Field(default_factory=list)
    evidence_ids_used: list[str] = Field(default_factory=list)
    evidence_provenance: dict[str, dict] = Field(default_factory=dict)
    prompt_version: str = PROMPT_VERSION
    model_id: str
    human_review_required: bool = True
    abstention_reason: str | None = None
    validation_status: Literal["NOT_RUN", "INVALID", "EXTRACTIVE_ONLY_REVIEW_REQUIRED"] = "NOT_RUN"
    provider_error_category: str | None = None
