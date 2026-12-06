"""Ayarlar: ortam değişkenlerinden (veya chatbot/.env dosyasından) okunur.

LLM_PROVIDER: gemini | groq | openai | openrouter | ollama | anthropic | mock
  mock → API anahtarı olmadan çalışır; cevabı bilgi tabanındaki en ilgili parçadan derler (demo yedeği).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # chatbot/

try:  # .env isteğe bağlı
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

# OpenAI uyumlu uç noktalar (hepsi /chat/completions konuşur)
OPENAI_COMPATIBLE = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-flash-latest", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-oss-120b", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "qwen2.5:7b", ""),
}


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    base_url: str
    api_key: str
    timeout_s: float
    top_k: int
    min_score: float
    knowledge_dir: Path
    cors_origins: list[str]


def load_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()

    if provider in OPENAI_COMPATIBLE:
        default_base, default_model, key_env = OPENAI_COMPATIBLE[provider]
        base_url = base_url or default_base
        model = model or default_model
        api_key = api_key or (os.getenv(key_env, "").strip() if key_env else "")
    elif provider == "anthropic":
        base_url = base_url or "https://api.anthropic.com"
        model = model or "claude-haiku-5-5"
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "").strip()
    else:
        provider = "mock"

    origins = os.getenv("CHAT_CORS_ORIGINS", "*")
    return Settings(
        provider=provider,
        model=model,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        timeout_s=float(os.getenv("LLM_TIMEOUT_S", "25")),
        top_k=int(os.getenv("CHAT_TOP_K", "5")),
        min_score=float(os.getenv("CHAT_MIN_SCORE", "1.0")),
        knowledge_dir=Path(os.getenv("CHAT_KNOWLEDGE_DIR", str(ROOT / "knowledge"))),
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
    )
