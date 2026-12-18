"""Pydantic schemas públicos de pedro-llm-router."""
from __future__ import annotations

import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field


class RouterConfig(BaseModel):
    """Configuracion del FailoverRouter. Serializable a/desde JSON."""
    openrouter_api_key: str = ""
    groq_api_key: str = ""
    orcarouter_api_key: str = ""
    models: list[str] = Field(default_factory=list)
    retryPerModel: int = 3
    delayBetweenRetriesMs: int = 1000
    timeoutMs: int = 30000
    # Espera en un 429 (limite de ritmo), antes de volver a probar el mismo modelo.
    maxRetryAfterMs: int = 60000      # si el provider pide mas, se pasa al siguiente
    delay429Ms: int = 5000            # sin Retry-After: base, se dobla; 0 = no esperar
    neverGiveUp: bool = False


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class AttemptRecord(BaseModel):
    model: str
    attempt_number: int
    started_at: float
    ended_at: float
    latency_ms: float
    success: bool
    error_type: str | None = None
    error_detail: str | None = None
    tokens_received: int = 0
    # Consumo declarado por el proveedor, distinto de los fragmentos recibidos.
    provider_tokens: int | None = None


class RouteMetadata(BaseModel):
    """Resultado completo de una request enrutada. Último yield de FailoverRouter.stream()."""
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt_preview: str = ""
    winning_model: str | None = None
    total_latency_ms: float = 0.0
    attempts: list[AttemptRecord] = Field(default_factory=list)
    failover_count: int = 0
    total_tokens: int = 0
    finished_at: float = Field(default_factory=time.time)
    succeeded: bool = False
