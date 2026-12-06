"""debug/width/<kişi>.jpg: satırlar ön | alt; sütunlar foto(ön) | önce | sabit alar_flare +2 | foto oranlı alar_flare."""
import sys
from pathlib import Path

import cv2
import numpy as np

BACK = Path("C:/nose3d/backend")
sys.path[:0] = [str(BACK), str(BACK / "tools")]
from scipy.spatial.transform import Rotation  # noqa: E402

from app.fit import Camera, _models, _rvec_from_euler, fit_detections  # noqa: E402
from app.nose_refine import photo_alar_ratio, width_from_photo  # noqa: E402
from app.nose_regions import apply_tools, build_nose_regions  # noqa: E402
from render_synthetic import render  # noqa: E402
from robustness import _server_image  # noqa: E402

OUT = Path("C:/nose3d/debug/width")
OUT.mkdir(parents=True, exist_ok=True)
flame, lm = _models(BACK / "assets")
F = np.asarray(flame.faces)
GRAY = np.tile(np.array([200.0, 190.0, 180.0]), (5023, 1))
S = 420


def crop_nose(img, cam, V):
    p = cam.project(V[flame.masks["nose"]])
    c = p.mean(0).astype(int)
    r = int(0.85 * np.ptp(p, 0).max())
    H, W = img.shape[:2]
    out = img[max(c[1] - r, 0):min(c[1] + r, H), max(c[0] - r, 0):min(c[0] + r, W)]
    return cv2.resize(out, (S, S), interpolation=cv2.INTER_AREA)


for p in sys.argv[1:]:
    imgs = {v: _server_image(Path(f"C:/nose3d/data/dev/{p}/{v}.jpeg")) for v in ["front", "right45", "left45", "right90", "left90"]}
    dets = {v: d for v, i in imgs.items() if (d := lm.detect(i)) is not None}
    fit = fit_detections(flame, dets)
    V0 = fit.vertices
    regions = build_nose_regions(V0, F)
    rep = {}
    Vp = width_from_photo(flame, V0, fit.cameras["front"], imgs["front"], dets["front"].points478, tool="alar_flare",
                          regions=regions, report=rep)
    Vc = apply_tools(V0, regions, {"alar_flare": 2.0})
    camF = fit.cameras["front"]
    camB = Camera.from_head_pose(Rotation.from_rotvec(_rvec_from_euler(0, -50, 0)).as_matrix(), np.array([0, 0.0, -0.45]), 1400.0, (900, 900))
    photo = imgs["front"].copy()
    ph = photo_alar_ratio(imgs["front"], dets["front"].points478)
    for x in ph["mp_x"]:
        cv2.circle(photo, (int(x), ph["y"]), 3, (0, 0, 255), -1)  # MP noktası (mavi, RGB'de)
    for x in ph["edge_x"]:
        cv2.circle(photo, (int(x), ph["y"]), 3, (255, 0, 0), -1)  # kenar (kırmızı)
    rows = []
    for cam, name in ((camF, "on"), (camB, "alt")):
        tiles = [crop_nose(photo, camF, V0) if name == "on" else np.full((S, S, 3), 230, np.uint8)]
        for V in (V0, Vc, Vp):
            tiles.append(crop_nose(render(V, F, GRAY, cam), cam, V0))
        rows.append(np.concatenate(tiles, 1))
    sheet = cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR)
    for i, t in enumerate(["foto (kirmizi=kenar)", "once", "sabit flare +2", f"foto flare {rep['value_mm']:+.1f}"]):
        cv2.putText(sheet, t, (8 + i * S, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / f"{p}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(p, f"foto oranı {rep['photo_ratio']:.3f} (MP {rep['mp_ratio']:.3f}) mesh {rep['mesh_ratio_before']:.3f} → "
             f"foto varyantı alar_flare {rep['value_mm']:+.2f} (ham {rep['raw_mm']:+.2f})")
