"""Bilgi tabanı: knowledge/<dil>/*.md dosyalarını okur, BM25 ile arar.

Dosya biçimi: üstte `---` arasında basit `anahtar: değer` satırları, sonra Markdown metin.
Her dosya bir "parça"dır (300–600 kelime üstüne çıkmayın). Yeni bilgi = yeni dosya; yeniden eğitim yok.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .textnorm import tokens


@dataclass
class Chunk:
    id: str
    title: str
    text: str
    lang: str = "tr"
    meta: dict = field(default_factory=dict)
    terms: Counter = field(default_factory=Counter)

    @property
    def approved_by(self) -> str:
        return self.meta.get("onaylayan", "")

    @property
    def status(self) -> str:
        return self.meta.get("durum", "")


def parse_markdown(path: Path, lang: str) -> Chunk:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = parts[2].strip()
    cid = meta.get("id", path.stem)
    title = meta.get("baslik", path.stem.replace("-", " "))
    return Chunk(id=cid, title=title, text=body, lang=meta.get("dil", lang), meta=meta)


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        for c in chunks:
            # başlık ve anahtar kelimeler iki kat ağırlıklı
            extra = f"{c.title} {c.title} {c.meta.get('anahtar', '')} {c.meta.get('anahtar', '')}"
            c.terms = Counter(tokens(f"{extra} {c.text}"))
        self.avgdl = (sum(sum(c.terms.values()) for c in chunks) / len(chunks)) if chunks else 1.0
        df: Counter = Counter()
        for c in chunks:
            df.update(set(c.terms))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def load(cls, root: Path) -> "KnowledgeBase":
        chunks: list[Chunk] = []
        for lang_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
            for f in sorted(lang_dir.glob("*.md")):
                if f.name.lower() == "readme.md":
                    continue
                chunks.append(parse_markdown(f, lang_dir.name))
        return cls(chunks)

    def score(self, query_terms: list[str], c: Chunk) -> float:
        dl = sum(c.terms.values()) or 1
        s = 0.0
        for t in set(query_terms):
            f = c.terms.get(t, 0)
            if not f:
                continue
            s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = tokens(query)
        if not q:
            return []
        scored = [(c, self.score(q, c)) for c in self.chunks]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def get(self, cid: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == cid), None)
