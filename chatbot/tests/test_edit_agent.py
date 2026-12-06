"""Sohbetle düzenleme (edit_agent) testleri. API anahtarı gerekmez; LLM yolu sahte httpx yanıtıyla test edilir."""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import edit_agent, llm, main
from app.config import Settings, load_settings

# backend/app/nose_regions.py ile aynı sınırlar (testte sabit; serviste istekle gelir)
SPECS = [
    ("dorsal_hump", "mm", -5, 4), ("tip_projection", "mm", -5, 5), ("tip_rotation", "deg", -25, 25),
    ("tip_width", "mm", -3.5, 2), ("alar_base_width", "mm", -5, 4), ("dorsal_width", "mm", -1.5, 1.5),
    ("radix", "mm", -4, 3.5), ("nose_length", "mm", -6, 6), ("columella", "mm", -4, 3.5),
    ("alar_flare", "mm", -4, 4), ("deviation", "%", 0, 100), ("supratip", "mm", -4, 2.5),
]
STEP = {"mm": 0.1, "deg": 0.5, "%": 1}


def ctx(**values: float) -> dict:
    return {
        "tools": {k: v for k, v in values.items() if v},
        "tool_specs": [{"id": i, "label": "", "unit": u, "min": lo, "max": hi, "step": STEP[u], "default": 0,
                        "value": values.get(i, 0)} for i, u, lo, hi in SPECS],
    }


@pytest.fixture()
def mock_settings() -> Settings:
    return Settings(**{**load_settings().__dict__, "provider": "mock", "api_key": ""})


def edits(result) -> list[tuple]:
    out = []
    for a in result.actions:
        if a["type"] == "set_tool":
            out.append((a["tool"], a["value"]))
        elif a["type"] in ("undo", "reset"):
            out.append((a["type"],))
    return out


# (mesaj, o anki değerler, beklenen eylemler)
CASES = [
    ("kemeri 2 mm azalt", {}, [("dorsal_hump", -2)]),
    ("kemeri 1 mm yükselt", {}, [("dorsal_hump", 1)]),
    ("Kemeri 2 milim azaltır mısın?", {}, [("dorsal_hump", -2)]),
    ("kemeri iki buçuk milimetre azalt", {}, [("dorsal_hump", -2.5)]),
    ("kemeri 2,5 mm azaltın", {}, [("dorsal_hump", -2.5)]),
    ("kemeri 2.5 mm azalt", {}, [("dorsal_hump", -2.5)]),
    ("kemeri 2 mm kaldır", {}, [("dorsal_hump", -2)]),  # "kemeri kaldırmak" = kemeri almak
    ("kemeri tamamen al", {}, [("dorsal_hump", -5)]),
    ("kemeri bir tık törpüle", {}, [("dorsal_hump", -1)]),
    ("kemer -2 mm olsun", {}, [("dorsal_hump", -2)]),
    ("kemeri 3 mm yap", {"dorsal_hump": -1}, [("dorsal_hump", -3)]),  # mutlak; işaret mevcut değerden
    ("kemeri 2 mm daha azalt", {"dorsal_hump": -1}, [("dorsal_hump", -3)]),  # göreli: current + delta
    ("burun ucunu 5 derece kaldır", {}, [("tip_rotation", 5)]),
    ("ucu 5° kaldır", {}, [("tip_rotation", 5)]),
    ("burun ucunu beş derece indir", {}, [("tip_rotation", -5)]),
    ("ucu 10 dereceye kaldır", {"tip_rotation": 4}, [("tip_rotation", 10)]),
    ("ucu biraz kaldır", {}, [("tip_rotation", 3)]),
    ("ucu 2 mm öne çıkar", {}, [("tip_projection", 2)]),
    ("burun ucunu 1 mm geriye al", {}, [("tip_projection", -1)]),
    ("ucu biraz incelt", {}, [("tip_width", -1)]),
    ("burnu yarım santim kısalt", {}, [("nose_length", -5)]),
    ("burnu 1 santim kısalt", {}, [("nose_length", -6)]),  # sıkıştırıldı
    ("burnu 2 mm uzat", {}, [("nose_length", 2)]),
    ("kanat tabanını 1,5 mm daralt", {}, [("alar_base_width", -1.5)]),
    ("kanatları biraz daralt", {}, [("alar_base_width", -1)]),
    ("kanat açıklığını 1 mm azalt", {}, [("alar_flare", -1)]),
    ("burun sırtını 1 mm daralt", {}, [("dorsal_width", -1)]),
    ("burun kökünü 1 mm indir", {}, [("radix", -1)]),
    ("kolumellayı 1 mm azalt", {}, [("columella", -1)]),
    ("uç üstünü 1 mm dolgunlaştır", {}, [("supratip", 1)]),
    ("eğriliği yüzde 50 düzelt", {}, [("deviation", 50)]),
    ("eğriliği %30 düzelt", {}, [("deviation", 30)]),
    ("kemeri 2 mm azalt ve ucu 5 derece kaldır", {}, [("dorsal_hump", -2), ("tip_rotation", 5)]),
    ("kemeri 1 mm azalt, ucu 3 derece kaldır", {}, [("dorsal_hump", -1), ("tip_rotation", 3)]),
    ("kemeri ve sırtı 1 mm azalt", {}, [("dorsal_hump", -1), ("dorsal_hump", -2)]),
    ("geri al", {"dorsal_hump": -2}, [("undo",)]),
    ("son değişikliği geri al", {"dorsal_hump": -2}, [("undo",)]),
    ("hepsini sıfırla", {"dorsal_hump": -2}, [("reset",)]),
    ("her şeyi eski haline getir", {"tip_rotation": 5}, [("reset",)]),
    ("kemeri sıfırla", {"dorsal_hump": -2, "tip_rotation": 5}, [("dorsal_hump", 0)]),
]


@pytest.mark.parametrize("msg,values,expected", CASES)
def test_edit_table(mock_settings, msg, values, expected):
    r = edit_agent.handle(msg, ctx(**values), mock_settings)
    assert r is not None, msg
    assert not r.needs_clarification and not r.refused, (msg, r.answer)
    assert edits(r) == expected, (msg, r.answer)


def test_clamp_is_reported(mock_settings):
    r = edit_agent.handle("burnu 1 santim kısalt", ctx(), mock_settings)
    a = r.actions[0]
    assert a == {"type": "set_tool", "tool": "nose_length", "value": -6.0, "previous": 0.0, "requested": -10.0, "clamped": True}
    assert "alt sınır −6 mm" in r.answer


def test_answer_template_and_focus(mock_settings):
    r = edit_agent.handle("kemeri 2 mm azalt", ctx(), mock_settings)
    assert r.answer.startswith("Burun sırtı kemeri: 0 → −2 mm (kemer azaltıldı).")
    assert "hekiminizin değerlendirmesine" in r.answer
    assert r.actions[-1] == {"type": "focus_tool", "tool": "dorsal_hump", "view": "right90"}
    assert r.actions[0]["previous"] == 0 and r.actions[0]["requested"] == -2 and r.actions[0]["clamped"] is False


def test_step_rounding(mock_settings):
    r = edit_agent.handle("ucu 2,3 derece kaldır", ctx(), mock_settings)
    assert edits(r) == [("tip_rotation", 2.5)]  # derece step 0.5


def test_already_at_limit(mock_settings):
    r = edit_agent.handle("kemeri 1 mm azalt", ctx(dorsal_hump=-5), mock_settings)
    assert edits(r) == [] and "sınırda" in r.answer


@pytest.mark.parametrize("msg,values", [
    ("ucu 3 mm kaldır", {}),  # açı aracına mm
    ("kemeri 5 derece azalt", {}),  # mm aracına derece
    ("kemeri çok azalt", {}),  # belirsiz miktar
    ("kemeri azalt", {}),  # miktar yok
    ("kemeri 3 mm yap", {}),  # +3 mü −3 mü?
    ("ucu 2 mm değiştir ve kemeri azalt", {}),  # biri belirsizse hiçbiri uygulanmaz
    ("burnu 2 mm daralt", {}),  # hangi bölge?
    ("kemeri 2 mm azalt ve ucu 3 mm kaldır", {}),
])
def test_needs_clarification_changes_nothing(mock_settings, msg, values):
    r = edit_agent.handle(msg, ctx(**values), mock_settings)
    assert r is not None and r.needs_clarification, (msg, r and r.answer)
    assert r.actions == []


@pytest.mark.parametrize("msg", [
    "burnumu güzelleştir", "ne kadar azaltmalıyım", "Bana en uygun burnu yap", "güzel bir burun yap",
    "kemeri azaltmalı mıyım", "ideal burnu ayarla",
])
def test_recommendation_refused(mock_settings, msg):
    r = edit_agent.handle(msg, ctx(), mock_settings)
    assert r is not None and r.refused and r.actions == []
    assert "Size özel öneri veremem" in r.answer


@pytest.mark.parametrize("msg", [
    "şişlik ne zaman iner", "kemer azaltma nasıl yapılır", "Burun ucunu 5 derece kaldırmak ne demek?",
    "Simülasyonda yaptığım değişiklik ne demek?", "fotoğrafı nasıl çekmeliyim", "hastanede kalmalı mıyım",
    "açık teknik mi kapalı mı",
])
def test_info_questions_go_to_rag(mock_settings, msg):
    assert edit_agent.handle(msg, ctx(), mock_settings) is None


def test_no_model(mock_settings):
    r = edit_agent.handle("kemeri 2 mm azalt", None, mock_settings)
    assert r.actions == [] and "modelinizi oluşturun" in r.answer


def test_limits_come_from_request(mock_settings):
    c = ctx()
    for t in c["tool_specs"]:
        if t["id"] == "dorsal_hump":
            t["min"] = -2
    r = edit_agent.handle("kemeri 4 mm azalt", c, mock_settings)
    assert r.actions[0]["value"] == -2 and r.actions[0]["clamped"] is True


# ----------------------------------------------------------------- /chat uç noktası
@pytest.fixture()
def client():
    return TestClient(main.app)


def test_chat_endpoint_edit(client):
    r = client.post("/chat", json={"message": "kemeri 2 mm azalt", "model_context": ctx()}).json()
    assert r["meta"]["intent"] == "edit" and r["meta"]["provider"] == "rule"
    assert r["actions"][0] == {"type": "set_tool", "tool": "dorsal_hump", "value": -2.0, "previous": 0.0,
                               "requested": -2.0, "clamped": False}
    assert r["flags"]["needs_clarification"] is False
    assert r["sources"] == []


def test_chat_endpoint_clarification_flag(client):
    r = client.post("/chat", json={"message": "ucu 3 mm kaldır", "model_context": ctx()}).json()
    assert r["flags"]["needs_clarification"] is True and r["actions"] == []


def test_chat_endpoint_guards_run_first(client):
    r = client.post("/chat", json={"message": "kemeri 2 mm azalt, burnum çok kanıyor nefes alamıyorum",
                                   "model_context": ctx()}).json()
    assert r["flags"]["urgent"] is True and r["meta"]["provider"] == "rule"
    assert not [a for a in r["actions"] if a["type"] in ("set_tool", "undo", "reset")]


def test_chat_endpoint_info_still_rag(client):
    r = client.post("/chat", json={"message": "Şişlik ne zaman iner?", "model_context": ctx()}).json()
    assert r["meta"]["intent"] == "chat" and r["sources"]


def test_chat_endpoint_v1_context_still_works(client):
    r = client.post("/chat", json={"message": "kemeri 2 mm azalt",
                                   "model_context": {"tools": {"dorsal_hump": -1}}}).json()
    assert r["actions"] == [] and "modelinizi" in r["answer"]


# ----------------------------------------------------------------- LLM fonksiyon çağrısı (sahte HTTP)
def _llm_settings(**kw) -> Settings:
    d = {**load_settings().__dict__, "provider": "groq", "base_url": "https://fake.test/v1", "api_key": "k", "model": "m"}
    d.update(kw)
    return Settings(**d)


def test_llm_tool_call_openai(monkeypatch):
    seen = {}

    def fake_post(url, json, headers, timeout):  # noqa: A002 - httpx imzası
        seen.update(url=url, json=json)
        call = {"id": "c1", "type": "function", "function": {
            "name": "set_tools",
            "arguments": _json({"edits": [{"tool": "tip_rotation", "mode": "relative", "amount": 4, "unit": "deg"}]})}}
        return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [call]}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    # Kural ayrıştırıcının anlamadığı bölge → LLM'e gider
    r = edit_agent.handle("burnun ucacığını 4 derece yukarı kaldır", ctx(), _llm_settings())
    assert seen["url"].endswith("/chat/completions")
    assert {t["function"]["name"] for t in seen["json"]["tools"]} == {"set_tools", "undo", "reset", "ask_clarification"}
    assert r.via == "groq" and edits(r) == [("tip_rotation", 4)]


def test_llm_output_is_validated(monkeypatch):
    def fake_post(url, json, headers, timeout):  # noqa: A002
        call = {"function": {"name": "set_tools", "arguments": _json(
            {"edits": [{"tool": "dorsal_hump", "mode": "relative", "amount": -30, "unit": "mm"}]})}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    r = edit_agent.handle("şu sırt çıkıntısını 30 mm azalt", ctx(), _llm_settings())
    # "sırt" kural ile çözülür; LLM'e gitmeden aynı sonuç: sıkıştırma kural yolunda da aynı doğrulamadan geçer
    assert edits(r)[0][0] == "dorsal_hump" and r.actions[0]["clamped"] is True
    ops = edit_agent.llm_parse(_llm_settings(), "x", edit_agent.parse_specs(ctx()))
    out = edit_agent.apply_ops(ops, edit_agent.parse_specs(ctx()), "groq")
    assert out.actions[0]["value"] == -5 and out.actions[0]["clamped"] is True


def test_llm_unknown_tool_and_unit_rejected(monkeypatch):
    def fake_post(url, json, headers, timeout):  # noqa: A002
        call = {"function": {"name": "set_tools", "arguments": _json(
            {"edits": [{"tool": "tip_rotation", "mode": "relative", "amount": 3, "unit": "mm"}]})}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    specs = edit_agent.parse_specs(ctx())
    out = edit_agent.apply_ops(edit_agent.llm_parse(_llm_settings(), "x", specs), specs, "groq")
    assert out.needs_clarification and out.actions == []
    out = edit_agent.apply_ops([edit_agent.Op("set", "nonexistent", mode="relative", amount=1, unit="mm")], specs)
    assert out.needs_clarification and out.actions == []


def test_llm_clarification_and_failure(monkeypatch):
    def fake_post(url, json, headers, timeout):  # noqa: A002
        call = {"function": {"name": "ask_clarification", "arguments": _json({"question": "Ne kadar?"})}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    r = edit_agent.handle("burnun ucacığını biraz yukarı kaldır", ctx(), _llm_settings())
    assert r.needs_clarification and r.answer == "Ne kadar?" and r.actions == []

    def boom(*a, **k):
        raise httpx.ConnectError("yok")

    monkeypatch.setattr(llm.httpx, "post", boom)
    r = edit_agent.handle("burnun ucacığını 4 derece yukarı kaldır", ctx(), _llm_settings())
    assert r.needs_clarification and r.actions == [] and r.via == "rule"


def test_llm_tool_call_anthropic(monkeypatch):
    def fake_post(url, headers, json, timeout):  # noqa: A002
        assert url.endswith("/v1/messages") and json["tools"][0]["input_schema"]["type"] == "object"
        return httpx.Response(200, json={"content": [{"type": "tool_use", "name": "undo", "input": {}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    calls = llm.complete_tools(_llm_settings(provider="anthropic", base_url="https://x"), "S",
                               [{"role": "user", "content": "q"}], edit_agent.llm_tool_schemas({}))
    assert calls == [{"name": "undo", "arguments": {}}]


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


@pytest.mark.parametrize("msg,mode", [
    ("standartlara uydur", "reference"), ("referans aralığına getir", "reference"),
    ("ölçüleri referans aralığına göre ayarla", "reference"),
    ("fotoğraftaki gibi yap", "photo"), ("burnumu bu fotoğrafa benzet", "photo"), ("örnek fotoğraf yükleyeceğim", "photo"),
])
def test_open_target_action(mock_settings, msg, mode):
    r = edit_agent.handle(msg, ctx(), mock_settings)
    assert r.actions == [{"type": "open_target", "mode": mode}]
    assert not any(a["type"] == "set_tool" for a in r.actions)


def test_open_target_needs_model_and_refusal_stays(mock_settings):
    assert edit_agent.handle("fotoğraftaki gibi yap", None, mock_settings).actions == []
    r = edit_agent.handle("bana en uygun burnu yap", ctx(), mock_settings)
    assert r.refused and r.actions == []
    assert edit_agent.handle("fotoğrafı nasıl çekmeliyim", ctx(), mock_settings) is None
