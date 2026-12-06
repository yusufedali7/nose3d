"""Hastanın simülasyonundaki araç değerlerini (changes.json biçimi) okunur metne çevirir.

Araç tanımları backend/app/nose_regions.py TOOLS ile aynıdır.
"""
from __future__ import annotations

from .textnorm import fold

# id: (etiket, birim, görünüm, +değer anlamı, −değer anlamı)
TOOLS: dict[str, tuple[str, str, str, str, str]] = {
    "dorsal_hump": ("Burun sırtı kemeri", "mm", "right90", "kemer belirginleşir", "kemer azaltılır"),
    "tip_projection": ("Burun ucu çıkıklığı", "mm", "right90", "uç öne çıkar", "uç geriye alınır"),
    "tip_rotation": ("Burun ucu kalkıklığı", "deg", "right90", "uç yukarı kalkar", "uç aşağı iner"),
    "tip_width": ("Burun ucu genişliği", "mm", "front", "uç genişler", "uç daralır"),
    "alar_base_width": ("Kanat tabanı genişliği", "mm", "bottom", "kanat tabanı genişler", "kanat tabanı daralır"),
    "dorsal_width": ("Burun sırtı genişliği", "mm", "front", "sırt genişler", "sırt daralır"),
    "radix": ("Burun kökü", "mm", "right90", "kök öne/yukarı gelir", "kök geriye alınır"),
    "nose_length": ("Burun uzunluğu", "mm", "right90", "burun uzar", "burun kısalır"),
    "columella": ("Delikler arası köprü", "mm", "right90", "köprü daha görünür olur", "köprü daha az görünür"),
    "alar_flare": ("Kanat açıklığı", "mm", "bottom", "kanatlar açılır", "kanatlar toplanır"),
    "deviation": ("Eğrilik düzeltme", "%", "front", "eğrilik düzeltilir", ""),
    "supratip": ("Uç üstü çukurluğu", "mm", "right45", "uç üstü dolgunlaşır", "uç üstü belirginleşir"),
}
UNIT_TR = {"mm": "mm", "deg": "derece", "%": "%"}

# Mesajda geçen kelimeden araç bulma (fold edilmiş, uzun ifadeler önce)
KEYWORDS: list[tuple[str, str]] = [
    ("sirt genis", "dorsal_width"), ("kanat taban", "alar_base_width"), ("kanat acik", "alar_flare"),
    ("uc genis", "tip_width"), ("ucu genis", "tip_width"), ("ucu kalk", "tip_rotation"), ("uc kalk", "tip_rotation"),
    ("kalkik", "tip_rotation"), ("rotasyon", "tip_rotation"), ("ucu cikik", "tip_projection"), ("projeksiyon", "tip_projection"),
    ("kemer", "dorsal_hump"), ("hump", "dorsal_hump"), ("burun koku", "radix"), ("radix", "radix"),
    ("uzunlu", "nose_length"), ("kolumella", "columella"), ("columella", "columella"), ("delikler arasi", "columella"),
    ("egrilik", "deviation"), ("egri", "deviation"), ("sapma", "deviation"), ("supratip", "supratip"), ("uc ustu", "supratip"),
]


def describe(model_context: dict | None) -> str:
    """{"tools": {...}, "units": {...}} → çok satırlı açıklama. Boş/eksikse ''."""
    if not model_context:
        return ""
    values = model_context.get("tools") or {}
    lines = []
    for tid, raw in values.items():
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if abs(v) < 1e-9 or tid not in TOOLS:
            continue
        label, unit, _view, plus, minus = TOOLS[tid]
        meaning = plus if v > 0 else minus
        sign = "+" if v > 0 else "−"
        num = f"{abs(v):g}".replace(".", ",")
        lines.append(f"- {label}: {sign}{num} {UNIT_TR.get(unit, unit)}" + (f" ({meaning})" if meaning else ""))
    if not lines:
        return "Kullanıcı simülasyonda henüz bir değişiklik yapmadı (tüm araçlar varsayılan değerde)."
    return "Kullanıcının simülasyonda yaptığı değişiklikler:\n" + "\n".join(lines)


def focus_actions(message: str) -> list[dict]:
    s = fold(message)
    for kw, tid in KEYWORDS:
        if kw in s:
            return [{"type": "focus_tool", "tool": tid, "view": TOOLS[tid][2]}]
    return []
