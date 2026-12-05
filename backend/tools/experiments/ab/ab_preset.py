"""A/B: NOSE3D_FIT_PRESET legacy vs ava256 (ikisinde de alar_flare +1 mm) p01–p04'te.
debug/ab_preset/<kişi>.jpg: satırlar ön | sağ45 | sol45 | yan (sağ90) | alt | burun yakın; sütunlar foto | legacy | ava256.
Çıktı: ab.json (görünüm başına px hata, ölçüler gerçek mm)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
BACK = Path("C:/nose3d/backend"); sys.path[:0] = [str(BACK), str(BACK / "tools")]
from scipy.spatial.transform import Rotation
import app.fit as fm
from app.fit import Camera, _models, _rvec_from_euler, fit_detections
from app.nose_refine import apply_alar_width_prior, metric_mm_to_fit
from benchmark_nose import load_anchors, nose_measures
from render_synthetic import render
from robustness import _server_image
OUT = Path("C:/nose3d/debug/ab_preset"); OUT.mkdir(parents=True, exist_ok=True)
flame, lm = _models(BACK / "assets"); F = np.asarray(flame.faces); A = load_anchors()
GRAY = np.tile(np.array([200.0, 190.0, 180.0]), (5023, 1)); S = 340
PRE = ("legacy", "ava256")

def box(cam, V, mask, k):
    p = cam.project(V[flame.masks[mask]]); c = (p.min(0) + p.max(0)) / 2; r = k * np.ptp(p, 0).max() / 2
    return int(c[0] - r), int(c[1] - r), int(c[0] + r), int(c[1] + r)

def cut(img, b):
    x0, y0, x1, y1 = b; H, W = img.shape[:2]
    pad = cv2.copyMakeBorder(img, H, H, W, W, cv2.BORDER_CONSTANT, value=(230, 230, 230))
    return cv2.resize(pad[y0 + H:y1 + H, x0 + W:x1 + W], (S, S), interpolation=cv2.INTER_AREA)

def synth_cam(yaw, pitch):
    return Camera.from_head_pose(Rotation.from_rotvec(_rvec_from_euler(yaw, pitch, 0)).as_matrix(), np.array([0, 0.0, -0.5]), 1400.0, (900, 900))

res = {}
for p in sys.argv[1:]:
    d = Path(f"C:/nose3d/data/dev/{p}")
    imgs = {v: _server_image(f) for v in ["front", "right45", "left45", "right90", "left90"] if (f := d / f"{v}.jpeg").exists()}
    dets = {v: x for v, i in imgs.items() if (x := lm.detect(i)) is not None}
    fits, Vs = {}, {}
    res[p] = {}
    for pre in PRE:
        fm.set_preset(pre)
        fit = fit_detections(flame, dets)
        k = metric_mm_to_fit(fit, dets)
        V = apply_alar_width_prior(flame, fit.vertices, mm_to_fit=k, value_mm=1.0)
        fits[pre], Vs[pre] = fit, V
        m = nose_measures(V * 1000, np.eye(3), A)
        res[p][pre] = {"px": {v: round(e, 2) for v, e in fit.px_error.items()},
                       "mm": {q: round(m[q] / k, 1) for q in ("length", "alar_width", "tip_projection")},
                       "mm_to_fit": round(k, 3)}
    fm.set_preset("ava256")
    rows = []
    ref = "ava256"
    for v in ("front", "right45", "left45", "right90"):
        if v in fits[ref].cameras:
            b = box(fits[ref].cameras[v], Vs[ref], "face", 1.25)
            tiles = [cut(imgs[v], b)] + [cut(render(Vs[pr], F, GRAY, fits[pr].cameras[v]), b) for pr in PRE]
            lab = v
        else:  # görünüm yok / yüz bulunamadı → yapay kamera, foto yalnızca küçültülür
            c = synth_cam(90, 0) if v == "right90" else synth_cam(0, 0)
            b = box(c, Vs[ref], "face", 1.25)
            ph = imgs.get(v)
            t0 = cv2.resize(ph, (S, S)) if ph is not None else np.full((S, S, 3), 230, np.uint8)
            tiles = [t0] + [cut(render(Vs[pr], F, GRAY, c), b) for pr in PRE]
            lab = f"{v} (yapay kamera)"
        rows.append((lab, tiles))
    c = synth_cam(0, -50); b = box(c, Vs[ref], "face", 1.25)
    rows.append(("alt", [np.full((S, S, 3), 230, np.uint8)] + [cut(render(Vs[pr], F, GRAY, c), b) for pr in PRE]))
    cf = fits[ref].cameras["front"]; b = box(cf, Vs[ref], "nose", 1.6)
    rows.append(("burun yakin", [cut(imgs["front"], b)] + [cut(render(Vs[pr], F, GRAY, fits[pr].cameras["front"]), b) for pr in PRE]))
    sheet = []
    for lab, tiles in rows:
        r = np.concatenate(tiles, 1)
        cv2.putText(r, lab, (8, S - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2)
        sheet.append(r)
    sheet = cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR)
    for i, t in enumerate(["foto", "legacy (+1)", "ava256 (+1)"]):
        cv2.putText(sheet, t, (8 + i * S, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / f"{p}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(p, json.dumps(res[p]), flush=True)
(OUT / "ab.json").write_text(json.dumps(res, indent=1))
