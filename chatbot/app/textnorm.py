"""Türkçe metin normalleştirme ve basit kök bulma (arama için)."""
from __future__ import annotations

import re

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_ASCII = str.maketrans({"ı": "i", "ğ": "g", "ü": "u", "ş": "s", "ö": "o", "ç": "c", "â": "a", "î": "i", "û": "u"})
_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "su", "o", "da", "de", "mi", "mu", "ne", "icin", "gibi", "kadar",
    "ben", "benim", "sen", "siz", "sizin", "biz", "ama", "fakat", "ise", "hem", "cok", "daha", "en",
    "nasil", "neden", "nedir", "midir", "mudur", "olur", "olmak", "oluyor", "var", "yok", "ki",
    "acaba", "lutfen", "merhaba", "tesekkur", "tesekkurler", "ya", "yani", "her", "hic", "sonra", "once",
    "the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "what", "how", "my", "i",
}


def fold(text: str) -> str:
    """Küçük harf + Türkçe karakterleri ASCII'ye katla (kullanıcı ı/i karıştırsa da eşleşsin)."""
    return text.translate(_TR_LOWER).lower().translate(_ASCII)


def stem(token: str) -> str:
    # Eklemeli dil için kaba ama etkili: ilk 5 harf ("şişlik", "şişliği", "şişmesi" → "sisli"/"sism"...)
    return token[:5] if len(token) > 5 else token


def tokens(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(fold(text)) if t not in STOPWORDS and len(t) > 1]
