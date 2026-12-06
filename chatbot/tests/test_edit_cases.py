"""Örnek vakayı sohbetle uygulama: değerler vakanınkiyle aynı (mutlak), araç sınırına sıkıştırılır; sayılı komutlar vaka sayılmaz."""
from dataclasses import replace

from app import edit_agent
from app.config import load_settings
from app.textnorm import fold

SPECS = [
    {"id": "dorsal_hump", "label": "Burun sırtı kemeri", "unit": "mm", "min": -5, "max": 4, "step": 0.1, "default": 0, "value": 0},
    {"id": "supratip", "label": "Uç üstü çukurluğu", "unit": "mm", "min": -4, "max": 2.5, "step": 0.1, "default": 0, "value": 0},
    {"id": "tip_rotation", "label": "Burun ucu kalkıklığı", "unit": "deg", "min": -25, "max": 25, "step": 0.5, "default": 0, "value": 0},
    {"id": "tip_projection", "label": "Burun ucu çıkıklığı", "unit": "mm", "min": -5, "max": 5, "step": 0.1, "default": 0, "value": 0},
    {"id": "nose_length", "label": "Burun uzunluğu", "unit": "mm", "min": -6, "max": 6, "step": 0.1, "default": 0, "value": 0},
]
CASES = [
    {"id": "demo-hump", "title": "Kemer alma", "changes": {"dorsal_hump": -3, "supratip": -1}},
    {"id": "demo-tip-lift", "title": "Burun ucu kaldırma", "changes": {"tip_rotation": 10, "tip_projection": 1}},
    {"id": "demo-shorten", "title": "Kısaltma ve kemer", "changes": {"nose_length": -9, "dorsal_hump": -2, "tip_rotation": 6}},
]
CTX = {"model_id": "m", "tools": {}, "units": {}, "tool_specs": SPECS, "cases": CASES}
S = replace(load_settings(), provider="mock", api_key="")


def sets(res):
    return {a["tool"]: a["value"] for a in res.actions if a["type"] == "set_tool"}


def test_case_by_name_applies_its_values():
    res = edit_agent.handle("Kemer alma vakasını uygula", CTX, S)
    assert sets(res) == {"dorsal_hump": -3.0, "supratip": -1.0}
    assert "Kemer alma" in res.answer and not res.needs_clarification


def test_case_phrasings():
    assert sets(edit_agent.handle("burun ucu kaldırma vakası gibi yap", CTX, S)) == {"tip_rotation": 10.0, "tip_projection": 1.0}
    assert set(sets(edit_agent.handle("kısaltma ve kemer örneğini dene", CTX, S))) == {"nose_length", "dorsal_hump", "tip_rotation"}


def test_case_values_are_clamped_to_model_limits():
    res = edit_agent.handle("kısaltma ve kemer vakasını uygula", CTX, S)
    assert sets(res)["nose_length"] == -6.0
    assert any(a.get("clamped") for a in res.actions if a["type"] == "set_tool")


def test_numeric_commands_are_not_cases():
    res = edit_agent.handle("burun ucunu 5 derece kaldır", CTX, S)
    assert sets(res) == {"tip_rotation": 5.0}


def test_no_model_no_case():
    ctx = {**CTX, "tool_specs": []}
    res = edit_agent.handle("kemer alma vakasını uygula", ctx, S)
    assert res.actions == []


def test_find_case_needs_title():
    assert edit_agent.find_case(fold("bir vaka uygula"), CASES) is None


TCTX = {**CTX, "cases": [{**c, "target_model_id": f"m-{c['id']}"} for c in CASES]}


def test_benzet_named_person_returns_target_match():
    res = edit_agent.handle("kemer alma kişisine benzet", TCTX, S)
    assert res.actions == [{"type": "target_match", "case_id": "demo-hump"}]


def test_benzet_alone_uses_remembered_target():
    res = edit_agent.handle("benzet", TCTX, S)
    assert res.actions == [{"type": "target_match", "case_id": None}]


def test_photo_benzet_still_opens_photo_panel():
    res = edit_agent.handle("bu fotoğrafa benzet", TCTX, S)
    assert res.actions and res.actions[0]["type"] == "open_target"


def test_case_uygula_still_applies_values():
    assert sets(edit_agent.handle("kemer alma vakasını uygula", TCTX, S)) == {"dorsal_hump": -3.0, "supratip": -1.0}
