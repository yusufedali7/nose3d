"""debug/nose_tri/<kişi>.jpg: satırlar foto | önce | sonra (fit kamerasıyla gölgeli geometri), sütunlar görünümler + burun yakın plan."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import IDX, F, flame, fit_detections, lm, nt, _server_image  # noqa: E402
sys.path.insert(0, "C:/nose3d/backend/tools")
from render_synthetic import render  # noqa: E402

OUT = Path("C:/nose3d/debug/nose_tri")
OUT.mkdir(parents=True, exist_ok=True)
GRAY = np.tile(np.array([200.0, 190.0, 180.0]), (5023, 1))
TH = 360


def tile(img, box=None):
    if box is not None:
        x0, y0, x1, y1 = box
        img = img[y0:y1, x0:x1]
    s = TH / img.shape[0]
    return cv2.resize(img, (round(img.shape[1] * s), TH), interpolation=cv2.INTER_AREA)


for p in sys.argv[1:]:
    views = ["right90", "right45", "front", "left45", "left90"]
    imgs = {v: _server_image(Path(f"C:/nose3d/data/dev/{p}/{v}.jpeg")) for v in views}
    dets = {v: d for v, i in imgs.items() if (d := lm.detect(i)) is not None}
    fit = fit_detections(flame, dets)
    rep = {}
    V1 = nt.refine(flame, fit.vertices, dets, fit.cameras, IDX, report=rep)
    rows = [[], [], []]
    for v in [v for v in views if v in fit.cameras]:
        cam = fit.cameras[v]
        H, W = cam.image_size
        pts = cam.project(fit.vertices[flame.masks["face"]])
        x0, y0 = np.clip(pts.min(0).astype(int) - 20, 0, None)
        x1, y1 = np.minimum(pts.max(0).astype(int) + 20, [W, H])
        nz = cam.project(fit.vertices[flame.masks["nose"]])
        c = nz.mean(0).astype(int)
        r = int(0.9 * np.ptp(nz, 0).max())
        nb = (max(c[0] - r, 0), max(c[1] - r, 0), min(c[0] + r, W), min(c[1] + r, H))
        ren = [cv2.cvtColor(imgs[v], cv2.COLOR_RGB2BGR)] + [cv2.cvtColor(render(V, F, GRAY, cam), cv2.COLOR_RGB2BGR) for V in (fit.vertices, V1)]
        for i, im in enumerate(ren):
            rows[i] += [tile(im, (x0, y0, x1, y1)), tile(im, nb)]
    for i, name in enumerate(("foto", "once", "sonra")):
        cv2.putText(rows[i][0], name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    wmax = max(sum(t.shape[1] for t in r) for r in rows)
    sheet = np.concatenate([cv2.copyMakeBorder(np.concatenate(r, 1), 0, 0, 0, wmax - sum(t.shape[1] for t in r), cv2.BORDER_CONSTANT) for r in rows], 0)
    cv2.imwrite(str(OUT / f"{p}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(p, "üçgenlenen", rep.get("n_used"), "maks δ", round(rep.get("max_offset_mm", 0), 1), "mm", rep.get("ms"), "ms",
          "nokta-yüzey", round(rep.get("dist_before_mm", 0), 2), "→", round(rep.get("dist_after_mm", 0), 2), "mm")
