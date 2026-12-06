"""LLM sağlayıcı adaptörü. complete(system, messages) -> str; complete_tools(...) -> fonksiyon çağrıları.

OpenAI uyumlu (Gemini, Groq, OpenAI, OpenRouter, Ollama) ve Anthropic desteklenir.
Hata olursa LLMError fırlatır; main.py bu durumda mock cevaba düşer (demo asla boş kalmaz).
"""
from __future__ import annotations

import json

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


# --------------------------------------------------------------------------- fonksiyon çağrısı (sohbetle düzenleme)
def complete_tools(settings: Settings, system: str, messages: list[dict], tools: list[dict],
                   max_tokens: int = 400) -> list[dict]:
    """Modelden fonksiyon çağrısı ister. tools: [{name, description, parameters(JSON şema)}].

    Dönüş: [{"name": ..., "arguments": {...}}]. Çağrı yoksa veya hata olursa LLMError.
    Çıktı edit_agent'ta kural tabanlı ayrıştırıcıyla AYNI doğrulamadan geçer; burada yorum yapılmaz.
    """
    if settings.provider == "mock":
        raise LLMError("mock sağlayıcı")
    if settings.provider != "ollama" and not settings.api_key:
        raise LLMError(f"{settings.provider} için API anahtarı yok (.env dosyasına bakın)")
    try:
        if settings.provider == "anthropic":
            calls = _anthropic_tools(settings, system, messages, tools, max_tokens)
        else:
            calls = _openai_tools(settings, system, messages, tools, max_tokens)
    except httpx.HTTPStatusError as e:
        raise LLMError(f"HTTP {e.response.status_code}: {e.response.text[:300]}") from e
    except httpx.HTTPError as e:
        raise LLMError(f"Bağlantı hatası: {e}") from e
    if not calls:
        raise LLMError("Model fonksiyon çağırmadı")
    return calls


def _openai_tools(s: Settings, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> list[dict]:
    headers = {"Content-Type": "application/json"}
    if s.api_key:
        headers["Authorization"] = f"Bearer {s.api_key}"
    payload = {
        "model": s.model,
        "messages": [{"role": "system", "content": system}, *messages],
        "tools": [{"type": "function", "function": t} for t in tools],
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if s.provider == "gemini":  # complete() ile aynı: düşünme token'ları fonksiyon çağrısını kesmesin
        payload["reasoning_effort"] = "none"
    r = httpx.post(f"{s.base_url}/chat/completions", json=payload, headers=headers, timeout=s.timeout_s)
    r.raise_for_status()
    data = r.json()
    try:
        raw_calls = data["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise LLMError(f"Beklenmeyen yanıt: {str(data)[:300]}") from e
    calls = []
    for c in raw_calls:
        fn = (c or {}).get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError as e:
                raise LLMError(f"Bozuk argüman: {args[:200]}") from e
        if fn.get("name"):
            calls.append({"name": fn["name"], "arguments": args if isinstance(args, dict) else {}})
    return calls


def _anthropic_tools(s: Settings, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> list[dict]:
    r = httpx.post(
        f"{s.base_url}/v1/messages",
        headers={"x-api-key": s.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": s.model, "system": system, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
              "tools": [{"name": t["name"], "description": t.get("description", ""), "input_schema": t["parameters"]}
                        for t in tools]},
        timeout=s.timeout_s,
    )
    r.raise_for_status()
    data = r.json()
    return [{"name": b.get("name"), "arguments": b.get("input") or {}}
            for b in data.get("content", []) if b.get("type") == "tool_use" and b.get("name")]
