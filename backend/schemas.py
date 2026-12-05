"""Strict public inference contracts."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class ChatTurn(StrictModel):
    role: Literal["CONTACT", "WRITER"]
    bubbles: list[str] = Field(min_length=1, max_length=12)

    @model_validator(mode="before")
    @classmethod
    def accept_text(cls, value):
        if isinstance(value, dict) and "text" in value and "bubbles" not in value:
            value = dict(value)
            value["bubbles"] = [value.pop("text")]
        return value


class GenerationRequest(StrictModel):
    turns: list[ChatTurn] = Field(min_length=1)
    temperature: float = Field(0.7, ge=0.05, le=1.5)
    top_p: float = Field(0.9, ge=0.1, le=1.0)
    max_new_tokens: int = Field(128, ge=8, le=256)
    seed: int | None = Field(None, ge=0)
    intent: str = ""
    facts: str = ""
    include_local_facts: bool = False


class ChatRequest(GenerationRequest):
    model_id: str = "mixed_v1"


class ChatResponse(StrictModel):
    model_id: str
    reply_bubbles: list[str]
    raw_reply: str
    tokens: int
    stop: Literal["EOS", "token_limit"]
    prompt_tokens: int
    latency_ms: float
    device: str


class CompareRequest(GenerationRequest):
    model_ids: list[str] | None = None


class CompareResponse(StrictModel):
    seed: int
    results: list[ChatResponse]


class ModelInfo(StrictModel):
    model_id: str
    label: str
    description: str
    available: bool
    sha256_short: str | None


class HealthResponse(StrictModel):
    status: Literal["ok"]
    device: str
    autocast: bool
    active_model: str | None
    local_facts_enabled: bool
    default_model: str
    models: list[ModelInfo]
