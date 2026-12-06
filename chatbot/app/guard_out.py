"""Çıkış kontrolü: LLM cevabındaki garanti/kesinlik ifadelerini ve doz bilgisini ayıklar."""
from __future__ import annotations

import re

from .textnorm import fold

_BANNED = [
    r"garanti", r"kesin(likle)? sonuc", r"%\s?100", r"yuzde ?yuz", r"risksiz", r"hic(bir)? risk(i)? (yok|olmaz|tasimaz)",
    r"hic iz (kalmaz|birakmaz)", r"\b\d+ ?mg\b", r"guarantee", r"100 ?%", r"risk[- ]free", r"no risk",
]
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

NOTE_TR = "Sonuçlar kişiden kişiye değişir; kesin bilgi için hekiminize danışın."
NOTE_EN = "Results vary from person to person; please ask your surgeon for advice specific to you."


def clean(answer: str, lang: str = "tr") -> tuple[str, bool]:
    """Yasaklı ifade içeren cümleleri çıkarır. (temiz_metin, değişti_mi) döner."""
    if not answer:
        return answer, False
    kept, dropped = [], False
    for paragraph in answer.split("\n"):
        sentences = _SENT_SPLIT.split(paragraph) if paragraph.strip() else [paragraph]
        good = [s for s in sentences if not any(re.search(p, fold(s)) for p in _BANNED)]
        dropped |= len(good) != len(sentences)
        kept.append(" ".join(good))
    text = "\n".join(kept).strip()
    if dropped:
        text = f"{text}\n\n{NOTE_EN if lang.startswith('en') else NOTE_TR}".strip()
    return text, dropped
