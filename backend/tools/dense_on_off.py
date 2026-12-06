"""NOSE3D_DENSE kapalı/açık görsel karşılaştırma → debug/dense_on_off/<kişi>.jpg (gitignore; resimler commit edilmez).

Sahibi: A. Girdi: aynı fotoğraflarla run_test_set.py iki kez (NOSE3D_DENSE=0 → --off, =1 → --on).
Sayfa (2 sıra × 5): foto ön | kapalı 0° | açık 0° | burun yakın 30° kapalı | açık
                    foto sağ 90 | kapalı +90° | açık +90° | burun yakın 0° kapalı | açık
Kullanım (backend/ içinden):
    ../venv/Scripts/python tools/dense_on_off.py --off ../outputs/dev_off --on ../outputs/dev_dense --photos ../data/dev
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / "tools")]

import benchmark_nose as bn  # noqa: E402
from robustness import F as FOCAL, H, W, _server_image, label, photo_tile, render_glb  # noqa: E402

OUT = BACKEND.parent / "debug" / "dense_on_off"
CROP = (240, 180)  # yakın çekim kesiti (y, x) px → H×W'ye büyütülür


def close_up(glb: Path, yaw: float, pronasale: int) -> np.ndarray:
    """render_glb ile aynı kamera; burun ucunun çevresi kesilip büyütülür."""
    import trimesh
    from scipy.spatial.transform import Rotation

    img = render_glb(glb, yaw)
    V = np.asarray(trimesh.load(glb, force="mesh", process=False).vertices)[pronasale]
    R = Rotation.from_euler("YXZ", [yaw, 0, 0], degrees=True).as_matrix()
    Xc = R @ V + np.array([0, 0.01, -0.6])
    u, v = W / 2 + FOCAL * Xc[0] / -Xc[2], H / 2 - FOCAL * Xc[1] / -Xc[2]
    y0 = int(np.clip(v - CROP[0] * 0.45, 0, H - CROP[0]))
    x0 = int(np.clip(u - CROP[1] / 2, 0, W - CROP[1]))
    return cv2.resize(img[y0:y0 + CROP[0], x0:x0 + CROP[1]], (W, H), interpolation=cv2.INTER_CUBIC)


def find_photo(folder: Path, view: str):
    f = next((p for p in sorted(folder.glob(f"{view}.*"))), None)
    return None if f is None else _server_image(f)


def sheet(pid: str, photos: Path, off: Path, on: Path, A: dict) -> np.ndarray:
    g0, g1 = off / pid / "head.glb", on / pid / "head.glb"
    tip = A["pronasale"]
    r1 = [label(photo_tile(find_photo(photos / pid, "front")), "foto on"), label(render_glb(g0, 0), "KAPALI 0"),
          label(render_glb(g1, 0), "ACIK 0"), label(close_up(g0, 30, tip), "burun 30 KAPALI"), label(close_up(g1, 30, tip), "burun 30 ACIK")]
    r2 = [label(photo_tile(find_photo(photos / pid, "right90")), "foto sag 90"), label(render_glb(g0, 90), "KAPALI +90"),
          label(render_glb(g1, 90), "ACIK +90"), label(close_up(g0, 0, tip), "burun 0 KAPALI"), label(close_up(g1, 0, tip), "burun 0 ACIK")]
    s = np.vstack([np.hstack(r1), np.hstack(r2)])
    cv2.putText(s, pid, (W * 5 - 160, 2 * H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 200), 3)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--people", nargs="*")
    a = ap.parse_args()
    A = bn.load_anchors()
    OUT.mkdir(parents=True, exist_ok=True)
    people = a.people or sorted(p.name for p in a.on.iterdir() if (p / "head.glb").exists() and (a.off / p.name / "head.glb").exists())
    for pid in people:
        cv2.imwrite(str(OUT / f"{a.photos.name}_{pid}.jpg"), sheet(pid, a.photos, a.off, a.on, A), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(pid, flush=True)
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
