"""Registro de métodos públicos de pedro-llm-router (para playground y pipelines).

Mismo contrato que ``pedro_video.registry`` / ``pedro_youtube.registry``. El único método
público de fondo es ``FailoverRouter.stream`` (async generator de tokens + metadata); el
handler lo consume entero y agrega el texto final, porque el motor de pipelines trabaja
con resultados síncronos, no con streams.
"""

from __future__ import annotations

import asyncio

from pedro_llm_router import ChatMessage, FailoverRouter, RouteMetadata, RouterConfig
from pedro_llm_router.router import RouterError


def _run_chat(get) -> tuple[str, RouteMetadata]:
    api_key = get("api_key")
    models = get("models")
    prompt = get("prompt")
    if not api_key:
        raise ValueError("Falta: api_key")
    if not models:
        raise ValueError("Falta: models (lista de modelos, ej. openrouter:gpt-4o-mini)")
    if not prompt:
        raise ValueError("Falta: prompt")

    models_list = models if isinstance(models, list) else [m.strip() for m in str(models).split(",") if m.strip()]
    config = RouterConfig(
        openrouter_api_key=api_key,
        models=models_list,
        retryPerModel=int(get("retry_per_model") or 2),
        timeoutMs=int(get("timeout_ms") or 30000),
    )
    messages: list[ChatMessage] = []
    system = get("system")
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.append(ChatMessage(role="user", content=prompt))

    async def _consume() -> tuple[str, RouteMetadata]:
        text = ""
        metadata: RouteMetadata | None = None
        async for item in FailoverRouter(config).stream(messages):
            if isinstance(item, str):
                text += item
            elif isinstance(item, RouteMetadata):
                metadata = item
        return text, metadata

    try:
        return asyncio.run(_consume())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_consume())
        finally:
            loop.close()


# ── Handlers ────────────────────────────────────────────────────────────────────

def _h_chat(get, params, ctx) -> dict:
    try:
        text, metadata = _run_chat(get)
    except RouterError as e:
        raise ValueError(f"Todos los modelos fallaron: {e}") from e
    return {
        "text": text,
        "winning_model": metadata.winning_model if metadata else None,
        "failover_count": metadata.failover_count if metadata else 0,
        "total_latency_ms": metadata.total_latency_ms if metadata else 0.0,
    }


# ── Registro ───────────────────────────────────────────────────────────────────

METHODS: list[dict] = [
    {
        "id": "chat", "group": "LLM", "label": "chat",
        "description": "Llama a una lista de modelos en cascada (failover automático si uno "
                       "falla o se agota) y devuelve el texto completo de la respuesta.",
        "fn": FailoverRouter, "handler": _h_chat, "result_kind": "text",
        "inputs": [
            {"key": "api_key",         "type": "text",     "label": "API key (OpenRouter)", "required": True,  "auto_from": None},
            {"key": "models",         "type": "text",     "label": "Modelos, separados por coma", "required": True, "auto_from": None},
            {"key": "prompt",          "type": "textarea", "label": "Prompt",               "required": True,  "auto_from": "text"},
            {"key": "system",         "type": "textarea", "label": "System prompt",        "required": False, "auto_from": None},
            {"key": "retry_per_model", "type": "number",   "label": "Reintentos por modelo", "required": False, "auto_from": None},
            {"key": "timeout_ms",      "type": "number",   "label": "Timeout (ms)",          "required": False, "auto_from": None},
        ],
        "outputs": ["text", "winning_model", "failover_count", "total_latency_ms"],
    },
]


_BY_ID = {m["id"]: m for m in METHODS}


def get_method(method_id: str) -> dict | None:
    return _BY_ID.get(method_id)


def public_methods() -> list[dict]:
    """Registro serializable para el frontend (sin el callable ni el handler)."""
    return [
        {
            "id": m["id"], "group": m["group"], "label": m["label"],
            "description": m["description"], "inputs": m["inputs"],
            "outputs": m["outputs"], "result_kind": m.get("result_kind", "raw"),
        }
        for m in METHODS
    ]


def pipeline_steps() -> list[dict]:
    """Catálogo de pasos de pipeline derivado del registro (excluye inputs type:file)."""
    return [
        {
            "id": m["id"], "label": m["label"], "description": m["description"],
            "inputs": [i for i in m["inputs"] if i.get("type") != "file"],
            "outputs": m["outputs"],
        }
        for m in METHODS
    ]
