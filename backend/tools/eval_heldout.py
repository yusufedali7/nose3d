"""Gerçek fotoğrafta ayrılmış görünüm (held-out) testi.

Sahibi: A. Kullanım: python backend/tools/eval_heldout.py data/dev/p01
Konfigürasyonlar:
  3v      : {front, right45, left45} ile fit → right90 / left90'a izdüşüm
  loo     : 5 görünümden biri (right90 veya left90) dışarıda, kalan 4 ile fit → dışarıdakine izdüşüm
  5v(in)  : 5 görünümle fit, right90/left90'daki iç (in-sample) hata (yalnızca referans)
Ayrılmış görünümde kamera = yalnızca poz fit'i (şekil dondurulmuş). İki poz modu:
  all     : görünümün tüm görünür landmark'larıyla (burun dahil)
  nonose  : burun landmark'ları HARİÇ → burun yerleşimi kameraya emilmez (daha katı)
Raporlanan: tüm landmark px, burun landmark px, burun ucu (MP 4) ve subnasale (MP 2) kayması
(ileri = burnun baktığı yönde, yukarı = görüntüde yukarı), px ve iris çapı ≈ 11.7 mm ile mm.
Overlay: debug/<kişi>/heldout/<konf>_<poz>_<görünüm>.png
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))
from app.fit import _models, fit_detections, landmark_weights, visible_mask  # noqa: E402
from app.landmarks import load_image, save_fit_overlay  # noqa: E402
from debug_overlay import find_views  # noqa: E402

SIDE = ("right90", "left90")
IRIS_MM = 11.7
MP_TIP, MP_SUBNASALE = 4, 2


def iris_mm_per_px(det) -> float:
    p = det.points478
    vert = max(np.linalg.norm(p[470] - p[472]), np.linalg.norm(p[475] - p[477]))  # dikey çap: yaw'a duyarsız
    return IRIS_MM / vert


def evaluate(flame, fit, det, view, image, out_png, pose_mode, nose_l):
    """Şekli dondurup yalnızca poz fit eder; hataları döndürür."""
    mask = None if pose_mode == "all" else ~nose_l
    res = fit_detections(flame, {view: det}, shape=fit.shape, lmk_mask=mask)
    cam = res.cameras[view]
    with torch.no_grad():
        V = torch.as_tensor(res.vertices, dtype=torch.float32, device=flame.device)[None]
        L = flame.landmarks(V)[0].cpu().numpy()
    proj = cam.project(L)
    yaw = np.degrees(np.arctan2(cam.R[0, 2], -cam.R[2, 2]))
    vis = visible_mask(flame, yaw)
    err = np.linalg.norm(proj - det.points105, axis=1)
    idx = {int(m): i for i, m in enumerate(flame.mp_landmark_indices)}
    side = 1.0 if yaw > 0 else -1.0
    mmpp = iris_mm_per_px(det)
    off = {}
    for name, mp_i in (("tip", MP_TIP), ("subnasale", MP_SUBNASALE)):
        d = proj[idx[mp_i]] - det.points478[mp_i]
        off[name] = {"forward_px": float(side * d[0]), "up_px": float(-d[1]),
                     "forward_mm": float(side * d[0] * mmpp), "up_mm": float(-d[1] * mmpp)}
    save_fit_overlay(image, det.points105, proj, res.vertices, flame.faces, cam, out_png, used=vis & (mask if mask is not None else True))
    return {"all_px": float(err[vis].mean()), "nose_px": float(err[vis & nose_l].mean()), "mm_per_px": mmpp,
            "yaw": float(yaw), "offset": off}


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    person = Path(sys.argv[1])
    flame, lm = _models(BACKEND / "assets")
    nose_l = landmark_weights(flame) >= 3.0
    images = {v: load_image(p) for v, p in find_views(person).items()}
    dets = {v: d for v, im in images.items() if (d := lm.detect(im)) is not None}
    print("yüz bulunan görünümler:", {v: round(d.yaw, 1) for v, d in dets.items()})
    out = BACKEND.parent / "debug" / person.name / "heldout"
    rows = {}
    base = ["front", "right45", "left45"]
    fit3 = fit_detections(flame, dets, views=base)
    fit5 = fit_detections(flame, dets, views=base + [v for v in SIDE if v in dets])
    for h in SIDE:
        if h not in dets:
            continue
        loo = fit_detections(flame, dets, views=base + [v for v in SIDE if v in dets and v != h])
        for name, fit in (("3v", fit3), ("loo", loo)):
            for pm in ("all", "nonose"):
                rows[(name, pm, h)] = evaluate(flame, fit, dets[h], h, images[h], out / f"{name}_{pm}_{h}.png", pm, nose_l)
        rows[("5v(in)", "-", h)] = {"all_px": fit5.px_error[h], "nose_px": float("nan"), "offset": None}
    print(f"\n{'konf':8s} {'poz':7s} {'görünüm':8s} {'tüm px':>7s} {'burun px':>9s}  uç ileri/yukarı (mm)   subnasale ileri/yukarı (mm)")
    for (name, pm, h), r in rows.items():
        o = r["offset"]
        tip = f"{o['tip']['forward_mm']:+5.1f} / {o['tip']['up_mm']:+5.1f}" if o else "  -"
        sub = f"{o['subnasale']['forward_mm']:+5.1f} / {o['subnasale']['up_mm']:+5.1f}" if o else "  -"
        print(f"{name:8s} {pm:7s} {h:8s} {r['all_px']:7.2f} {r['nose_px']:9.2f}  {tip:20s}  {sub}")
    print("mm/px (iris):", {h: round(rows[("3v", "all", h)]["mm_per_px"], 3) for h in SIDE if ("3v", "all", h) in rows})
    print("fit odakları (px):", {k: round(c.focal) for k, c in fit5.cameras.items()})
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout.json").write_text(json.dumps({"|".join(k): v for k, v in rows.items()}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
