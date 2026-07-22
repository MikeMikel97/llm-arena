"""LLM Арена — тонкий интерфейс поверх движка promptfoo.

Сценарий один: N вопросов × M моделей (OpenRouter), каждый ответ оценивает
ИИ-судья (llm-rubric). Всё остальное promptfoo обрезано.
"""

import asyncio
import os
import time

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse

PROMPTFOO = os.environ.get("PROMPTFOO_URL", "http://promptfoo:3000")
OR_KEY = os.environ["OPENROUTER_API_KEY"]
OR_BASE = "https://openrouter.ai/api/v1"

# Кандидаты в выпадающий список; реальная доступность на ключе проверяется пробой.
CANDIDATE_MODELS = [
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "openai/gpt-4.1-mini",
    "openai/gpt-4.1-nano",
    "openai/gpt-4.1",
    "anthropic/claude-3.5-haiku",
    "anthropic/claude-sonnet-4",
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
    "google/gemini-2.5-pro",
    "meta-llama/llama-3.1-8b-instruct",
    "meta-llama/llama-3.3-70b-instruct",
    "mistralai/mistral-nemo",
    "mistralai/mistral-small-3.2-24b-instruct",
    "qwen/qwen-2.5-72b-instruct",
    "deepseek/deepseek-chat-v3-0324",
    "x-ai/grok-3-mini",
    "moonshotai/kimi-k2",
]

app = FastAPI(title="LLM Арена")

_models_cache: dict = {"ts": 0.0, "available": None}
_pricing_cache: dict = {"ts": 0.0, "prices": {}}


def _headers():
    return {"Authorization": f"Bearer {OR_KEY}", "Content-Type": "application/json"}


async def _probe_one(client: httpx.AsyncClient, model: str) -> tuple[str, bool]:
    ok, _ = await _probe_detail(client, model)
    return model, ok


async def _probe_detail(
    client: httpx.AsyncClient, model: str
) -> tuple[bool, str | None]:
    """Пробный запрос в 1 токен. Возвращает (доступна?, текст ошибки)."""
    try:
        r = await client.post(
            f"{OR_BASE}/chat/completions",
            headers=_headers(),
            json={
                "model": model,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}],
            },
            timeout=25,
        )
        if r.status_code == 200:
            return True, None
        try:
            msg = (r.json().get("error") or {}).get("message") or r.text[:200]
        except Exception:
            msg = r.text[:200]
        return False, f"HTTP {r.status_code}: {msg}"
    except Exception as e:
        return False, str(e)[:200]


def _entry(model: str, prices: dict) -> dict:
    p = prices.get(model, {})
    vendor, _, label = model.partition("/")
    return {
        "id": model,
        "label": label or model,
        "vendor": vendor if label else "",
        "price_in": round(p.get("prompt", 0) * 1e6, 3),
        "price_out": round(p.get("completion", 0) * 1e6, 3),
        "known": model in prices,
    }


async def _load_pricing() -> dict:
    now = time.time()
    if _pricing_cache["prices"] and now - _pricing_cache["ts"] < 86400:
        return _pricing_cache["prices"]
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get(f"{OR_BASE}/models", headers=_headers(), timeout=30)
            r.raise_for_status()
            prices = {}
            for m in r.json().get("data", []):
                p = m.get("pricing") or {}
                try:
                    prices[m["id"]] = {
                        "prompt": float(p.get("prompt") or 0),
                        "completion": float(p.get("completion") or 0),
                    }
                except (TypeError, ValueError):
                    continue
            if prices:
                _pricing_cache.update(ts=now, prices=prices)
    except Exception:
        pass
    return _pricing_cache["prices"]


@app.get("/api/models")
async def api_models(refresh: int = 0):
    """popular = проверенный набор для быстрого клика;
    catalog = ВЕСЬ каталог OpenRouter (для автодополнения и цен)."""
    now = time.time()
    prices = await _load_pricing()
    if _models_cache["available"] is None or refresh or now - _models_cache["ts"] > 86400:
        async with httpx.AsyncClient() as client:
            results = await asyncio.gather(
                *[_probe_one(client, m) for m in CANDIDATE_MODELS]
            )
        _models_cache.update(ts=now, available=[m for m, ok in results if ok])
    popular = [_entry(m, prices) for m in _models_cache["available"]]
    catalog = [_entry(m, prices) for m in sorted(prices.keys())]
    return {"popular": popular, "catalog": catalog}


@app.get("/api/validate_model")
async def validate_model(model: str):
    """Проверяет, что модель существует и доступна на нашем ключе."""
    model = model.strip()
    if not model or "/" not in model:
        return {
            "ok": False,
            "id": model,
            "error": "ID должен быть в формате vendor/model, например aion-labs/aion-3.0",
        }
    async with httpx.AsyncClient() as client:
        ok, err = await _probe_detail(client, model)
    prices = await _load_pricing()
    e = _entry(model, prices)
    e["ok"] = ok
    e["error"] = err
    return e


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))
