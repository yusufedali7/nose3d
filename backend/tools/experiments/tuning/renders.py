"""debug/fit_tune/<kişi>_nose.jpg: satırlar ön | yan (sağ 90) | alt; sütunlar foto | legacy (+2) | ava256 (+1). Gri, doku yok."""
import sys
from pathlib import Path
import cv2, numpy as np
BACK = Path("C:/nose3d/backend"); sys.path[:0] = [str(BACK), str(BACK / "tools")]
from scipy.spatial.transform import Rotation
import app.fit as fm
from app.fit import Camera, _models, _rvec_from_euler, fit_detections
from app.nose_refine import apply_alar_width_prior, metric_mm_to_fit
from render_synthetic import render
from robustness import _server_image
OUT = Path("C:/nose3d/debug/fit_tune"); OUT.mkdir(parents=True, exist_ok=True)
flame, lm = _models(BACK / "assets"); F = np.asarray(flame.faces)
GRAY = np.tile(np.array([200.0, 190.0, 180.0]), (5023, 1)); S = 360
def crop(img, cam, V):
    p = cam.project(V[flame.masks["nose"]]); c = p.mean(0).astype(int); r = int(0.9 * np.ptp(p, 0).max())
    H, W = img.shape[:2]
    return cv2.resize(img[max(c[1]-r,0):min(c[1]+r,H), max(c[0]-r,0):min(c[0]+r,W)], (S, S), interpolation=cv2.INTER_AREA)
def cam(yaw, pitch):
    return Camera.from_head_pose(Rotation.from_rotvec(_rvec_from_euler(yaw, pitch, 0)).as_matrix(), np.array([0, 0.0, -0.45]), 1400.0, (900, 900))
for p in sys.argv[1:]:
    d = Path(f"C:/nose3d/data/dev/{p}")
    imgs = {v: _server_image(f) for v in ["front", "right45", "left45", "right90", "left90"] if (f := d / f"{v}.jpeg").exists()}
    dets = {v: x for v, i in imgs.items() if (x := lm.detect(i)) is not None}
    Vs = {}
    for pre, flare in (("legacy", 2.0), ("ava256", 1.0)):
        fm.set_preset(pre); fit = fit_detections(flame, dets)
        Vs[pre] = apply_alar_width_prior(flame, fit.vertices, mm_to_fit=metric_mm_to_fit(fit, dets), value_mm=flare)
    fm.set_preset("ava256")
    views = [("on", cam(0, 0), imgs["front"]), ("yan", cam(90, 0), imgs.get("right90")), ("alt", cam(0, -50), None)]
    rows = []
    for name, c, ph in views:
        Vref = Vs["ava256"]
        if ph is not None and name == "on":
            t0 = crop(ph, fit.cameras["front"], fit.vertices)
        else:
            t0 = np.full((S, S, 3), 230, np.uint8)
        rows.append(np.concatenate([t0] + [crop(render(Vs[k], F, GRAY, c), c, Vref) for k in ("legacy", "ava256")], 1))
    sheet = cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR)
    for i, t in enumerate(["foto", "legacy +2", "ava256 +1"]):
        cv2.putText(sheet, t, (8 + i * S, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / f"{p}_nose.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(p, "ok")
