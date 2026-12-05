"""Burun iyileştirmeyi sentetik kişilerde doğrular: gerçek kafaya göre burun hatası (mm).

Sahibi: A. Kullanım: python backend/tools/validate_nose.py data/synth/n01 data/synth/n02 ... [--methods fit profile]
Klasörler render_synthetic.py --nose 2.5 [--profile] ile üretilmiş olmalı (truth.json içinde 'vertices').
Ölçek gözlemlenemediğinden karşılaştırma yüz bölgesinde en iyi tek ölçekle yapılır.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))
from app.fit import VIEW_YAW_DEG, _models, fit_detections  # noqa: E402
from app.landmarks import load_image  # noqa: E402
from app.nose_refine import Segmenter, refine_nose  # noqa: E402
from debug_overlay import find_views  # noqa: E402


def nose_err_mm(V, T, face, nose) -> float:
    k = (V[face] * T[face]).sum() / (V[face] ** 2).sum()
    return float(1000 * np.linalg.norm(k * V[nose] - T[nose], axis=1).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--methods", nargs="+", default=["fit", "profile"])
    args = ap.parse_args()
    flame, lm = _models(BACKEND / "assets")
    seg = Segmenter(BACKEND / "assets") if "profile" in args.methods else None
    face, nose = flame.masks["face"], flame.masks["nose"]
    table = {m: [] for m in args.methods}
    for d in args.dirs:
        T = np.array(json.loads((d / "truth.json").read_text())["vertices"])
        images = {v: load_image(p) for v, p in find_views(d).items()}
        dets = {v: lm.detect(images[v]) for v in VIEW_YAW_DEG if v in images}
        fit = fit_detections(flame, dets)
        row = []
        for m in args.methods:
            rep: dict = {}
            if m == "fit":
                V = fit.vertices
            else:
                V = refine_nose(flame, fit, images, nose, dets=dets, segmenter=seg, report=rep,
                                debug_dir=BACKEND.parent / "debug" / d.name, force=True)
            e = nose_err_mm(V, T, face, nose)
            table[m].append(e)
            extra = ""
            if m == "profile" and not rep.get("skipped", True):
                extra = " " + str({k: (round(v["profile_px_before"], 1), round(v["profile_px_after"], 1))
                                   for k, v in rep["views"].items()}) + f" maks δ {rep['max_offset_mm']:.1f} mm"
            row.append(f"{m} {e:.2f}{extra}")
        print(f"{d.name}: " + " | ".join(row))
    print("ORTALAMA: " + " | ".join(f"{m} {np.mean(v):.2f} mm" for m, v in table.items()))
    base = np.array(table["fit"]) if "fit" in table else None
    if base is not None:
        for m, v in table.items():
            if m != "fit":
                v = np.array(v)
                print(f"{m}: ortalama {'iyileşti' if v.mean() < base.mean() else 'kötüleşti'}, "
                      f"kötüleşen kişi sayısı {(v > base).sum()}/{len(v)}")


if __name__ == "__main__":
    main()
