"""LLM Арена — тонкий интерфейс поверх движка promptfoo.

Сценарий один: N вопросов × M моделей (OpenRouter), каждый ответ оценивает
ИИ-судья (llm-rubric). Всё остальное promptfoo обрезано.
"""

import os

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


def _headers():
    return {"Authorization": f"Bearer {OR_KEY}", "Content-Type": "application/json"}


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))
