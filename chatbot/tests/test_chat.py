"""Chatbot testleri: API anahtarı gerektirmez (mock sağlayıcı + sahte HTTP)."""
from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app import guard_in, guard_out, llm, main, model_context
from app.config import Settings, load_settings


@pytest.fixture()
def client():
    return TestClient(main.app)


@pytest.mark.parametrize("msg", [
    "Burnumdan durmayan kanama var", "nefes alamıyorum", "ateşim 39 derece", "gözüm bulanık görüyorum",
    "kanama durmuyor", "I can't breathe",
])
def test_emergency_is_fixed_text(client, msg):
    r = client.post("/chat", json={"message": msg, "lang": "en" if msg.startswith("I") else "tr"}).json()
    assert r["flags"]["urgent"] is True
    assert "112" in r["answer"]
    assert r["meta"]["provider"] == "rule"


@pytest.mark.parametrize("msg,kind", [
    ("Burun estetiği kaç para?", "price"), ("fiyatı nedir", "price"), ("aspirin içebilir miyim", "medication"),
    ("kaç mg ağrı kesici alayım", "medication"), ("merhaba", "greeting"),
])
def test_rule_intents(msg, kind):
    assert guard_in.check(msg).kind == kind


def test_pii_masked():
    out = guard_in.check("TC 12345678901, tel 0532 123 45 67, mail a@b.com şişlik ne zaman iner")
    assert "12345678901" not in out.text and "0532" not in out.text and "a@b.com" not in out.text
    assert set(out.masked) == {"[TC_KIMLIK]", "[TELEFON]", "[E_POSTA]"}


def test_retrieval_finds_right_chunk(client):
    cases = {
        "Şişlik ne zaman iner?": "sislik-morluk",
        "gözlük ne zaman takabilirim": "gunluk-hayata-donus",
        "açık teknik mi kapalı mı": "acik-kapali-teknik",
        "fotoğrafı nasıl çekmeliyim": "nose3d-fotograf-cekimi",
        "septum eğriliği nefes": "septorinoplasti-nefes",
    }
    for q, cid in cases.items():
        r = client.post("/chat", json={"message": q}).json()
        assert cid in [s["id"] for s in r["sources"]][:2], (q, r["sources"])


def test_out_of_scope(client):
    r = client.post("/chat", json={"message": "Bugün borsa ne olur?"}).json()
    assert r["flags"]["out_of_scope"] is True


def test_model_context_and_action(client):
    r = client.post("/chat", json={
        "message": "Simülasyonda yaptığım değişiklik ne demek?",
        "model_context": {"tools": {"tip_rotation": 5, "dorsal_hump": -2}},
    }).json()
    assert "Burun ucu kalkıklığı: +5 derece" in r["answer"]
    assert "Burun sırtı kemeri: −2 mm" in r["answer"]
    r = client.post("/chat", json={"message": "kemer azaltma nasıl yapılır"}).json()
    assert r["actions"] == [{"type": "focus_tool", "tool": "dorsal_hump", "view": "right90"}]


def test_describe_empty():
    assert model_context.describe(None) == ""
    assert "henüz" in model_context.describe({"tools": {"tip_width": 0}})


def test_guard_out_removes_guarantees():
    text, changed = guard_out.clean("Burnunuz küçülür. Sonuç %100 garantilidir. Kontrole gidin.")
    assert changed and "garanti" not in text and "Kontrole gidin." in text


def _settings(**kw) -> Settings:
    base = load_settings()
    d = {**base.__dict__, "provider": "groq", "base_url": "https://fake.test/v1", "api_key": "k", "model": "m"}
    d.update(kw)
    return Settings(**d)


def test_openai_compatible_request_shape(monkeypatch):
    seen = {}

    def fake_post(url, json, headers, timeout):
        seen.update(url=url, json=json, headers=headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Merhaba [1]"}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    out = llm.complete(_settings(), "SYS", [{"role": "user", "content": "soru"}])
    assert out == "Merhaba [1]"
    assert seen["url"] == "https://fake.test/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer k"
    assert seen["json"]["messages"][0] == {"role": "system", "content": "SYS"}


def test_anthropic_request_shape(monkeypatch):
    def fake_post(url, headers, json, timeout):
        assert url.endswith("/v1/messages") and headers["x-api-key"] == "k" and json["system"] == "SYS"
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Tamam"}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    assert llm.complete(_settings(provider="anthropic", base_url="https://x"), "SYS", [{"role": "user", "content": "q"}]) == "Tamam"


def test_llm_failure_falls_back_to_kb(client, monkeypatch):
    monkeypatch.setattr(main, "settings", _settings())

    def boom(*a, **k):
        raise llm.LLMError("HTTP 429")

    monkeypatch.setattr(main.llm, "complete", boom)
    r = client.post("/chat", json={"message": "Şişlik ne zaman iner?"}).json()
    assert r["flags"]["degraded"] is True
    assert "Demo modu" in r["answer"]
