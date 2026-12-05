"""MP 478'den burun noktalarını seç: ön görünüm ışını FLAME burun maskesine (tümü burun vertex'i olan üçgen) düşen."""
import sys
from pathlib import Path

import numpy as np

BACK = Path("C:/nose3d/backend")
sys.path[:0] = [str(BACK), str(BACK / "tools"), str(Path(__file__).parent)]
from app.fit import _models, fit_detections  # noqa: E402
from robustness import _server_image  # noqa: E402
import nose_tri as nt  # noqa: E402

flame, lm = _models(BACK / "assets")
F = np.asarray(flame.faces)
nose_faces = np.where(np.isin(F, flame.masks["nose"]).all(1))[0]
emb = set(int(i) for i in flame.mp_landmark_indices)
hits = np.zeros(478, int)
for p in ["p01", "p02", "p03", "p04"]:
    imgs = {v: _server_image(Path(f"C:/nose3d/data/dev/{p}/{v}.jpeg")) for v in ["front", "right45", "left45", "right90", "left90"]}
    dets = {v: d for v, i in imgs.items() if (d := lm.detect(i)) is not None}
    fit = fit_detections(flame, dets)
    tri, _ = nt.correspondences(fit.vertices, F, fit.cameras["front"], dets["front"].points478, nose_faces)
    hits += tri >= 0
sel = [i for i in range(478) if hits[i] == 4]
print("4/4:", len(sel), sel)
print("gömülü (105) olanlar:", [i for i in sel if i in emb])
print("3/4:", [i for i in range(478) if hits[i] == 3])
