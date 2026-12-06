"""Sentetik: üçgenlenen noktalar gerçek yüzeye ne kadar uzak (MP yanlılığı mı, yöntem mi)?"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import F, IDX, NOSE, flame, fit_detections, lm, load_image, nt, scale_to  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402


def dense(V, faces, n=6):
    """Üçgen içi örnekleme → yoğun yüzey noktaları (en yakın nokta ≈ yüzeye uzaklık)."""
    A, B, C = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            a, b = i / n, j / n
            pts.append(A + a * (B - A) + b * (C - A))
    return np.concatenate(pts)


for d in sys.argv[1:]:
    d = Path(d)
    T = np.array(json.loads((d / "truth.json").read_text())["vertices"])
    imgs = {v: load_image(d / f"{v}.png") for v in ["front", "right45", "left45"]}
    dets = {v: x for v, i in imgs.items() if (x := lm.detect(i)) is not None}
    fit = fit_detections(flame, dets)
    V0 = fit.vertices
    band = nt.NoseBand(flame, V0, NOSE)
    fs = np.where(np.isin(F, band.idx).all(1))[0]
    ftri, bary, X, use = nt.build_targets(V0, F, dets, fit.cameras, IDX, fs, list(dets))
    k = scale_to(V0, T)
    tree_T = cKDTree(dense(T, F[fs]))
    S0 = (V0[F[ftri[use]]] * bary[use][:, :, None]).sum(1)
    dX = tree_T.query(k * X[use])[0] * 1000
    dS = tree_T.query(k * S0)[0] * 1000
    # derinlik yönü (ön kamera ışını boyunca) işaretli fark: X fit yüzeyinin önünde mi arkasında mı
    ray = nt.pixel_rays(fit.cameras["front"], dets["front"].points478[np.array(IDX)[use]])
    along = ((X[use] - S0) * ray).sum(1) * 1000
    print(f"{d.name}: gerçek yüzeye uzaklık — üçgenlenen X {np.median(dX):.2f} mm (ort {dX.mean():.2f}), "
          f"fit yüzeyi S0 {np.median(dS):.2f} mm | X−S0 ışın boyunca ort {along.mean():+.2f} mm (+ = kameradan uzak)")
