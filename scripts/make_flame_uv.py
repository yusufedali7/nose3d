"""FLAME_texture.npz → flame_uv.npz (yalnızca UV düzeni: vt, ft).

Sahibi: B

FLAME_texture.npz istatistiksel doku (mean, tex_dir; CC BY-NC-SA) da içerir; onları KOPYALAMAYIZ.
flame_model.load_uv_template (A) `flame_uv.npz` içinde `vt` (V_uv, 2) ve `ft` (F, 3) bekler.

Kullanım:
    python scripts/make_flame_uv.py                       # varsayılan: backend/assets/flame/
    python scripts/make_flame_uv.py --src X.npz --out Y.npz
Çıktı backend/assets/ altında kalır; .gitignore (*.npz) — commit edilmez.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

FLAME_DIR = Path(__file__).resolve().parents[1] / "backend" / "assets" / "flame"
REQUIRED = ("vt", "ft")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=FLAME_DIR / "FLAME_texture.npz")
    ap.add_argument("--out", type=Path, default=FLAME_DIR / "flame_uv.npz")
    args = ap.parse_args()

    if not args.src.exists():
        print(f"Bulunamadı: {args.src}", file=sys.stderr)
        return 1
    with np.load(args.src) as z:
        keys = list(z.files)
        print(f"{args.src.name} anahtarları: {keys}")
        missing = [k for k in REQUIRED if k not in keys]
        if missing:
            print(f"Eksik anahtar(lar): {missing} — flame_uv.npz üretilmedi", file=sys.stderr)
            return 1
        vt = z["vt"].astype(np.float64)
        ft = z["ft"].astype(np.int64)

    if vt.ndim != 2 or vt.shape[1] != 2 or ft.ndim != 2 or ft.shape[1] != 3:
        print(f"Beklenmeyen biçim: vt {vt.shape}, ft {ft.shape}", file=sys.stderr)
        return 1
    if ft.min() < 0 or ft.max() >= len(vt):
        print(f"ft indeksleri vt aralığı dışında: [{ft.min()}, {ft.max()}] / {len(vt)}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, vt=vt, ft=ft)
    print(f"yazıldı: {args.out} | vt {vt.shape} [{vt.min():.3f}, {vt.max():.3f}] | ft {ft.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
