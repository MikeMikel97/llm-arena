"""LLM Арена — тонкий интерфейс поверх движка promptfoo.

Сценарий один: N вопросов × M моделей (OpenRouter), каждый ответ оценивает
ИИ-судья (llm-rubric). Всё остальное promptfoo обрезано.
"""

import asyncio
import os
import re
import time
import json as jsonlib

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PROMPTFOO = os.environ.get("PROMPTFOO_URL", "http://promptfoo:3000")
OR_KEY = os.environ["OPENROUTER_API_KEY"]
OR_BASE = "https://openrouter.ai/api/v1"
RUN_PREFIX = "Арена: "

# Лимиты стоимости прогона (защита от abuse: без них один запрос = неограниченный счёт).
MAX_QUESTIONS = int(os.environ.get("ARENA_MAX_QUESTIONS", "20"))
MAX_MODELS = int(os.environ.get("ARENA_MAX_MODELS", "8"))
MAX_QUESTION_CHARS = int(os.environ.get("ARENA_MAX_QUESTION_CHARS", "8000"))
MAX_OUTPUT_TOKENS = int(os.environ.get("ARENA_MAX_OUTPUT_TOKENS", "2048"))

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

def _nj_safe(s: str) -> str:
    """Гасим nunjucks-синтаксис в пользовательском тексте, чтобы движок
    не пытался его рендерить как шаблон."""
    return s.replace("{{", "{ {").replace("}}", "} }").replace("{%", "{ %")


def build_rubric(question: str, instruction: str) -> str:
    """Промпт судьи: видит вопрос, инструкцию моделей, критерий и ответ.
    Вопрос/инструкция вшиты литералами (не через vars — надёжнее)."""
    sys_txt = (
        "Ты — строгий и беспристрастный оценщик ответов ИИ-моделей. "
        "Тебе дан ВОПРОС, на который отвечала модель"
        + (", и ИНСТРУКЦИЯ, которой модель обязана была следовать" if instruction else "")
        + ". Оцени ОТВЕТ строго по КРИТЕРИЮ"
        + (" с учётом ИНСТРУКЦИИ (если ответ следует инструкции — это плюс, а не минус)" if instruction else "")
        + ". Верни ТОЛЬКО валидный JSON без пояснений вокруг, вида: "
        '{"pass": true|false, "score": число от 0 до 1, "reason": "краткое обоснование"}. '
        "Поле reason ОБЯЗАТЕЛЬНО пиши на русском языке, одно-два предложения."
    )
    user_parts = [f"ВОПРОС:\n{_nj_safe(question)}"]
    if instruction:
        user_parts.append(f"ИНСТРУКЦИЯ ДЛЯ МОДЕЛИ:\n{_nj_safe(instruction)}")
    user_parts.append("КРИТЕРИЙ ОЦЕНКИ:\n{{rubric}}")
    user_parts.append("ОТВЕТ МОДЕЛИ ДЛЯ ОЦЕНКИ:\n{{output}}")
    return jsonlib.dumps(
        [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ],
        ensure_ascii=False,
    )

app = FastAPI(title="LLM Арена", docs_url=None, redoc_url=None, openapi_url=None)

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
        return False, f"HTTP {r.status_code}: {_sanitize(msg)}"
    except Exception as e:
        return False, _sanitize(str(e)[:200])


def _sanitize(msg: str) -> str:
    """Вычищает из сообщений апстримов их бренды и URL перед показом в UI."""
    msg = re.sub(r"https?://\S+", "", msg)
    msg = re.sub(r"openrouter(\.ai)?", "шлюз", msg, flags=re.I)
    msg = re.sub(r"promptfoo", "движок", msg, flags=re.I)
    return msg.strip()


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
                top = m.get("top_provider") or {}
                try:
                    prices[m["id"]] = {
                        "prompt": float(p.get("prompt") or 0),
                        "completion": float(p.get("completion") or 0),
                        "max_out": top.get("max_completion_tokens"),
                        "ctx": m.get("context_length"),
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


class RunRequest(BaseModel):
    name: str = ""
    instruction: str = ""
    questions: list[str] = Field(min_length=1, max_length=MAX_QUESTIONS)
    models: list[str] = Field(min_length=1, max_length=MAX_MODELS)
    judge: str
    criteria: str


@app.post("/api/run")
async def api_run(req: RunRequest):
    questions = [q.strip() for q in req.questions if q.strip()]
    if not questions:
        raise HTTPException(400, "Нет вопросов")
    # потолки стоимости: число вопросов/моделей и длина вопроса
    if len(questions) > MAX_QUESTIONS:
        raise HTTPException(400, f"Слишком много вопросов (лимит {MAX_QUESTIONS})")
    if len(req.models) > MAX_MODELS:
        raise HTTPException(400, f"Слишком много моделей (лимит {MAX_MODELS})")
    oversized = next((q for q in questions if len(q) > MAX_QUESTION_CHARS), None)
    if oversized is not None:
        raise HTTPException(413, f"Вопрос слишком длинный (лимит {MAX_QUESTION_CHARS} симв.)")
    if req.instruction.strip():
        prompt = jsonlib.dumps(
            [
                {"role": "system", "content": req.instruction.strip()},
                {"role": "user", "content": "{{question}}"},
            ],
            ensure_ascii=False,
        )
    else:
        prompt = "{{question}}"

    base = questions[0]
    name = req.name.strip() or (base[:60] + ("…" if len(base) > 60 else ""))
    prices = await _load_pricing()

    # запас под входной промпт: у части моделей max_completion = весь контекст,
    # и без резерва OpenRouter отвечает 400 «не влезает»
    est_prompt = max(
        (len(q) + len(req.instruction)) // 3 + 500 for q in questions
    )
    reserve = max(8192, est_prompt * 2)

    def cap(model: str) -> int:
        # без явного max_tokens promptfoo сам режет генерацию на 1024 токенах,
        # поэтому ставим потолок = собственный максимум модели из каталога,
        # но не выше демо-лимита MAX_OUTPUT_TOKENS (защита от дорогих длинных ответов)
        info = prices.get(model) or {}
        cands = [MAX_OUTPUT_TOKENS]
        if info.get("max_out"):
            cands.append(int(info["max_out"]))
        if info.get("ctx"):
            cands.append(max(1024, int(info["ctx"]) - reserve))
        return min(cands)

    config = {
        "description": RUN_PREFIX + name,
        "prompts": [prompt],
        "providers": [
            {"id": f"openrouter:{m}", "config": {"max_tokens": cap(m)}}
            for m in req.models
        ],
        "tests": [
            {
                "vars": {"question": q},
                "options": {
                    "provider": {
                        "id": f"openrouter:{req.judge}",
                        "config": {"max_tokens": cap(req.judge)},
                    },
                    "rubricPrompt": build_rubric(q, req.instruction.strip()),
                },
                "assert": [{"type": "llm-rubric", "value": req.criteria.strip()}],
            }
            for q in questions
        ],
    }
    async with httpx.AsyncClient() as client:
        r = await client.post(
            f"{PROMPTFOO}/api/eval/job", json=config, timeout=30
        )
    if r.status_code != 200:
        raise HTTPException(502, f"движок оценки отказал: {_sanitize(r.text[:300])}")
    return {"job": r.json()["id"]}


def _transform(result: dict, config: dict | None, prices: dict) -> dict:
    """promptfoo result -> компактная структура для UI."""
    entries = result.get("results", [])
    by_q: dict[int, dict] = {}
    model_stats: dict[str, dict] = {}

    for e in entries:
        pid = (e.get("provider") or {}).get("id", "")
        model = pid.split(":", 1)[-1]
        tidx = e.get("testIdx", 0)
        gr = e.get("gradingResult") or {}
        comp = (gr.get("componentResults") or [{}])[0]
        score = comp.get("score", gr.get("score"))
        if score is None:
            score = 1.0 if e.get("success") else 0.0
        reason = comp.get("reason") or gr.get("reason") or ""
        tu = e.get("tokenUsage") or {}
        p = prices.get(model, {})
        cost = tu.get("prompt", 0) * p.get("prompt", 0) + tu.get(
            "completion", 0
        ) * p.get("completion", 0)
        output = (e.get("response") or {}).get("output")
        answer = (
            output
            if isinstance(output, str)
            else ("" if output is None else jsonlib.dumps(output, ensure_ascii=False))
        )
        # promptfoo кладёт в entry.error и вердикт проваленного ассерта
        # (failureReason=1) — это НЕ сбой, ответ есть и его надо показывать.
        # Жёсткая ошибка = сбой запроса (failureReason=2 / response.error / пусто).
        resp_err = (e.get("response") or {}).get("error")
        error = resp_err or (
            e.get("error") if (e.get("failureReason") == 2 or not answer) else None
        )

        cell = {
            "model": model,
            "answer": answer,
            "error": error,
            "score": round(float(score), 3),
            "pass": bool(gr.get("pass", e.get("success"))),
            "reason": reason,
            "latency_ms": e.get("latencyMs", 0),
            "tokens": tu.get("total", 0),
            "cost": round(cost, 6),
        }
        q = (e.get("vars") or {}).get("question", f"#{tidx + 1}")
        row = by_q.setdefault(tidx, {"question": q, "cells": []})
        row["cells"].append(cell)

        st = model_stats.setdefault(
            model, {"scores": [], "lat": [], "tokens": 0, "cost": 0.0, "errors": 0}
        )
        st["scores"].append(float(score))
        st["lat"].append(e.get("latencyMs", 0))
        st["tokens"] += tu.get("total", 0)
        st["cost"] += cost
        if error:
            st["errors"] += 1

    summary = []
    for m, st in model_stats.items():
        n = max(len(st["scores"]), 1)
        summary.append(
            {
                "model": m,
                "avg_score": round(sum(st["scores"]) / n, 3),
                "avg_latency_ms": round(sum(st["lat"]) / n),
                "tokens": st["tokens"],
                "cost": round(st["cost"], 6),
                "errors": st["errors"],
            }
        )
    summary.sort(key=lambda s: (-s["avg_score"], s["avg_latency_ms"]))

    criteria = ""
    instruction = ""
    if config:
        try:
            tests = config.get("tests") or []
            if tests:
                criteria = (tests[0].get("assert") or [{}])[0].get("value", "")
            praw = (config.get("prompts") or [""])[0]
            if praw.startswith("["):
                for msg in jsonlib.loads(praw):
                    if msg.get("role") == "system":
                        instruction = msg.get("content", "")
        except Exception:
            pass

    rows = [by_q[k] for k in sorted(by_q)]
    # порядок ячеек в строках — как в summary (лучшие слева)
    order = {s["model"]: i for i, s in enumerate(summary)}
    for row in rows:
        row["cells"].sort(key=lambda c: order.get(c["model"], 99))

    return {
        "summary": summary,
        "winner": summary[0]["model"] if summary else None,
        "rows": rows,
        "criteria": criteria,
        "instruction": instruction,
    }


@app.get("/api/run/{job_id}")
async def api_run_status(job_id: str):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{PROMPTFOO}/api/eval/job/{job_id}", timeout=30)
    if r.status_code != 200:
        raise HTTPException(502, "движок не отвечает")
    d = r.json()
    status = d.get("status")
    if status in ("complete",):
        prices = await _load_pricing()
        out = _transform(d.get("result") or {}, None, prices)
        out["status"] = "complete"
        out["evalId"] = d.get("evalId")
        return out
    if status in ("error", "failed"):
        logs = d.get("logs") or []
        return {"status": "error", "error": "\n".join(map(str, logs[-5:]))}
    return {"status": status or "in-progress"}


@app.get("/api/history")
async def api_history():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{PROMPTFOO}/api/results", timeout=30)
    if r.status_code != 200:
        raise HTTPException(502, "движок не отвечает")
    items = []
    for e in r.json().get("data", []):
        desc = e.get("description") or ""
        if not desc.startswith(RUN_PREFIX):
            continue
        items.append(
            {
                "evalId": e["evalId"],
                "name": desc[len(RUN_PREFIX):],
                "createdAt": e.get("createdAt"),
                "numTests": e.get("numTests"),
                "passRate": e.get("passRate"),
            }
        )
    return {"runs": items}


@app.get("/api/history/{eval_id}")
async def api_history_item(eval_id: str):
    if not re.fullmatch(r"[\w:.-]+", eval_id):
        raise HTTPException(400, "bad id")
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{PROMPTFOO}/api/results/{eval_id}", timeout=30)
    if r.status_code != 200:
        raise HTTPException(404, "прогон не найден")
    data = r.json().get("data") or {}
    prices = await _load_pricing()
    out = _transform(data.get("results") or {}, data.get("config"), prices)
    out["status"] = "complete"
    out["evalId"] = eval_id
    return out


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))
