"""Burun araçlarının önce/sonra görüntüleri → debug/tools/<araç>.png (anatomik görünüyor mu?).

Sahibi: A. Kullanım:
  python backend/tools/render_nose_tools.py                 # ortalama FLAME kafası, 12 araç
  python backend/tools/render_nose_tools.py --glb backend/outputs/<id>/head.glb --only core
Satırlar: profil / ön / alt. Sütunlar: ağırlık haritası | min uç | önce | max uç.
--glb ile fit edilmiş bir kafa (ilk 5023 vertex = FLAME sırası) kullanılır; çıktı yalnızca yerelde kalır (debug/).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))
from app.nose_regions import CORE_TOOL_IDS, apply_tools, build_nose_regions  # noqa: E402
from pick_nose_anchors import mean_head, render_views  # noqa: E402

SKIN = np.array([222.0, 184.0, 160.0])
HEAT = np.array([230.0, 60.0, 40.0])


def label(img: np.ndarray, text: str) -> np.ndarray:
    import cv2

    img = img.copy()
    cv2.rectangle(img, (0, img.shape[0] - 26), (img.shape[1], img.shape[0]), (30, 30, 30), -1)
    cv2.putText(img, text, (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", type=Path, help="fit edilmiş kafa (yalnızca yerel)")
    ap.add_argument("--only", choices=["core", "all"], default="all")
    ap.add_argument("--out", type=Path, default=BACKEND.parent / "debug" / "tools")
    args = ap.parse_args()

    fl, V = mean_head(BACKEND / "assets")
    F = fl.faces
    if args.glb:
        import trimesh

        V = np.asarray(trimesh.load(args.glb, force="mesh", process=False).vertices[:5023], dtype=np.float64)
    regions = build_nose_regions(V, F)
    A = regions["landmarks"]
    center = (V[A["nasion"]] + V[A["subnasale"]]) / 2
    colors = np.tile(SKIN, (len(V), 1))
    colors[fl.masks["lips"]] = (175, 95, 95)
    args.out.mkdir(parents=True, exist_ok=True)
    views = ("profile", "front", "bottom")
    for tool in regions["tools"]:
        if args.only == "core" and tool["id"] not in CORE_TOOL_IDS:
            continue
        w = np.zeros(len(V))
        w[tool["vertices"]] = tool["weights"]
        heat = colors + (HEAT - colors) * (w / max(w.max(), 1e-9))[:, None]
        cols = [[label(render_views(V, F, heat, center, (v,), size=360), "agirlik") for v in views]]
        for val, name in ((tool["min"], "min"), (0, "once"), (tool["max"], "max")):
            V2 = apply_tools(V, regions, {tool["id"]: val})
            tiles = [render_views(V2, F, colors, center, (v,), size=360) for v in views]
            cols.append([label(t, f"{name} {val:+g} {tool['unit']}" if val else "once") for t in tiles])
        img = np.concatenate([np.concatenate([c[i] for c in cols], 1) for i in range(len(views))], 0)
        cv2.putText(img, f"{tool['id']} ({tool['label_tr']})", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.imwrite(str(args.out / f"{tool['id']}.png"), img)
        print("Yazıldı:", args.out / f"{tool['id']}.png")


if __name__ == "__main__":
    main()
