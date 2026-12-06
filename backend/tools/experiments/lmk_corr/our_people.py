"""Landmark düzeltmesi: bizim kişilerde (data/dev/pNN, GT yok) etki denetimi.

Sahibi: A. Düzeltmesiz / düzeltmeli fit: görünüm başına px hatası, burun ölçüleri (fit birimi, mm, ölçeksiz)
ve vertex kayması (burun / yüz). Kullanım (backend/ içinden):
    ../venv/Scripts/python tools/experiments/lmk_corr/our_people.py [app/lmk_correction.json]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))

import benchmark_nose as bn  # noqa: E402
from robustness import _server_image, find_inputs  # noqa: E402


def main() -> int:
    from app import fit as fit_mod
    from app.fit import _models, load_lmk_offset

    corr = sys.argv[1] if len(sys.argv) > 1 else str(BACKEND / "app" / "lmk_correction.json")
    off = load_lmk_offset(corr)
    flame, lm = _models(BACKEND / "assets")
    A = bn.load_anchors()
    face, nose = flame.masks["face"], flame.masks["nose"]
    I = np.eye(3)
    print("| kişi | px kapalı → açık (görünüm) | burun kayması ort/maks mm | yüz kayması ort mm | uzunluk | kanat | çıkıklık |")
    print("|---|---|---|---|---|---|---|")
    for p in sorted((BACKEND.parent / "data" / "dev").iterdir()):
        if not p.is_dir():
            continue
        files = {k: v for k, v in find_inputs(p).items() if k != "video"}
        dets = {}
        for v, f in files.items():
            im = _server_image(f)
            if im is not None and (d := lm.detect(im)) is not None:
                dets[v] = d
        a = fit_mod.fit_detections(flame, dets, lmk_offset=None)
        b = fit_mod.fit_detections(flame, dets, lmk_offset=off)
        s, R, t = bn.umeyama(b.vertices[np.setdiff1d(face, nose)], a.vertices[np.setdiff1d(face, nose)])
        Vb = s * b.vertices @ R.T + t
        dn = np.linalg.norm(Vb[nose] - a.vertices[nose], axis=1) * 1000
        df = np.linalg.norm(Vb[face] - a.vertices[face], axis=1) * 1000
        ma, mb = bn.nose_measures(a.vertices * 1000, I, A), bn.nose_measures(Vb * 1000, I, A)
        px = " ".join(f"{v} {a.px_error[v]:.2f}→{b.px_error[v]:.2f}" for v in a.px_error)
        print(f"| {p.name} | {px} | {dn.mean():.2f}/{dn.max():.2f} | {df.mean():.2f} | "
              + " | ".join(f"{ma[q]:.1f}→{mb[q]:.1f}" for q in ("length", "alar_width", "tip_projection")) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
