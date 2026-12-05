"""Debug overlay: fotoğraf + 105 tespit noktası (yeşil) + izdüşen FLAME landmark'ları (kırmızı) + tel kafes.

Sahibi: A. Kullanım: python backend/tools/debug_overlay.py data/dev/<kişi> [--full]
Varsayılan yalnızca rijit fit (ortalama kafa; eksen/aynalama kontrolü). --full: şekil fit'i de yapar.
Çıktı: debug/<kişi>/<görünüm>_overlay.png. Gri noktalar = fit'te kullanılmayan uzak yan noktaları.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.fit import fit_multiview  # noqa: E402

VIEWS = ("front", "right45", "left45", "right90", "left90")
EXTS = (".jpg", ".jpeg", ".png")


def find_views(person_dir: Path) -> dict[str, Path]:
    out = {}
    for v in VIEWS:
        for ext in EXTS + tuple(e.upper() for e in EXTS):
            if (p := person_dir / f"{v}{ext}").exists():
                out[v] = p
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("person_dir", type=Path)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    views = find_views(args.person_dir)
    if "front" not in views:
        sys.exit(f"{args.person_dir}: front.(jpg|png) yok")
    out = BACKEND.parent / "debug" / args.person_dir.name
    res = fit_multiview(views, debug_dir=out, rigid_only=not args.full)
    for v, e in res.px_error.items():
        print(f"{v}: ortalama hata {e:.2f} px -> {out / (v + '_overlay.png')}")


if __name__ == "__main__":
    main()
