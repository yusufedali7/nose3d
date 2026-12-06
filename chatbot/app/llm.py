"""LLM sağlayıcı adaptörü. Tek fonksiyon: complete(system, messages) -> str.

OpenAI uyumlu (Gemini, Groq, OpenAI, OpenRouter, Ollama) ve Anthropic desteklenir.
Hata olursa LLMError fırlatır; main.py bu durumda mock cevaba düşer (demo asla boş kalmaz).
"""
from __future__ import annotations

import httpx

from .config import Settings


class LLMError(RuntimeError):
    pass


def complete(settings: Settings, system: str, messages: list[dict], max_tokens: int = 700) -> str:
    if settings.provider == "mock":
        raise LLMError("mock sağlayıcı")
    if settings.provider != "ollama" and not settings.api_key:
        raise LLMError(f"{settings.provider} için API anahtarı yok (.env dosyasına bakın)")
    try:
        if settings.provider == "anthropic":
            return _anthropic(settings, system, messages, max_tokens)
        return _openai_compatible(settings, system, messages, max_tokens)
    except httpx.HTTPStatusError as e:
        body = e.response.text[:300]
        raise LLMError(f"HTTP {e.response.status_code}: {body}") from e
    except httpx.HTTPError as e:
        raise LLMError(f"Bağlantı hatası: {e}") from e


def _openai_compatible(s: Settings, system: str, messages: list[dict], max_tokens: int) -> str:
    headers = {"Content-Type": "application/json"}
    if s.api_key:
        headers["Authorization"] = f"Bearer {s.api_key}"
    payload = {
        "model": s.model,
        "messages": [{"role": "system", "content": system}, *messages],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    if s.provider == "gemini":
        # Gemini 3.x düşünen modeller düşünme token'larını max_tokens'tan harcar; cevap yarıda kesilir.
        payload["reasoning_effort"] = "none"
    r = httpx.post(f"{s.base_url}/chat/completions", json=payload, headers=headers, timeout=s.timeout_s)
    r.raise_for_status()
    data = r.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Beklenmeyen yanıt: {str(data)[:300]}") from e
    if isinstance(content, list):  # bazı sağlayıcılar parça listesi döner
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if not content or not str(content).strip():
        raise LLMError("Boş yanıt")
    return str(content).strip()


def _anthropic(s: Settings, system: str, messages: list[dict], max_tokens: int) -> str:
    r = httpx.post(
        f"{s.base_url}/v1/messages",
        headers={"x-api-key": s.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": s.model, "system": system, "messages": messages, "max_tokens": max_tokens, "temperature": 0.2},
        timeout=s.timeout_s,
    )
    r.raise_for_status()
    data = r.json()
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
    if not text:
        raise LLMError(f"Boş yanıt: {str(data)[:300]}")
    return text
