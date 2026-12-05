"""Bilinen şekilli FLAME kafasını 0°/±45° render eder → fit için sentetik test girdisi.

Sahibi: A. Kullanım: python backend/tools/render_synthetic.py [--out data/synth/s01] [--seed 1]
Çıktı: front.png, right45.png, left45.png, truth.json (β, kameralar). data/ git'e girmez.
Amaç: işaret/aynalama kurallarını ve fit'in doğruluğunu gerçek fotoğraf olmadan doğrulamak.
Yaw kuralı: right45 = +45° (kişinin sağ yanağı görünür).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.fit import Camera, _rvec_from_euler  # noqa: E402
from app.flame_model import load_flame  # noqa: E402

SKIN, LIPS, SCLERA, IRIS, BG = (222, 184, 160), (175, 95, 95), (235, 235, 230), (60, 45, 35), (110, 120, 135)


def vertex_colors(flame, V: np.ndarray) -> np.ndarray:
    c = np.tile(np.array(SKIN, float), (len(V), 1))
    c[flame.masks["lips"]] = LIPS
    for side in ("left_eyeball", "right_eyeball"):
        idx = flame.masks[side]
        c[idx] = SCLERA
        ctr = V[idx].mean(0)
        front = idx[(V[idx, 2] - ctr[2]) > 0.009]
        c[front] = IRIS
    return c


def nose_bumps(flame, V: np.ndarray, rng, amp: float) -> np.ndarray:
    """Burun maskesinde 3 simetrik Gauss tümseği (normal yönünde, yarıçap 8 mm, genlik ~N(0, amp))."""
    fn = np.cross(V[flame.faces[:, 1]] - V[flame.faces[:, 0]], V[flame.faces[:, 2]] - V[flame.faces[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, flame.faces[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    nose = flame.masks["nose"]
    mid = nose[np.abs(V[nose, 0]) < 0.004]  # orta hat: tümsekler simetrik kalsın
    d = np.zeros(len(V))
    for c in rng.choice(mid, 3, replace=False):
        r2 = np.square(V - V[c]).sum(1)
        d += rng.normal(0, amp) * np.exp(-r2 / (2 * 0.008**2))
    w = np.zeros(len(V))
    w[nose] = 1.0
    return (d * w)[:, None] * vn


def render(V: np.ndarray, faces: np.ndarray, colors: np.ndarray, cam: Camera) -> np.ndarray:
    H, W = cam.image_size
    Xc = V @ cam.R.T + cam.t
    depth = Xc[:, 2]  # OpenCV kamera +Z'ye bakar
    uv = cam.project(V)
    fn = np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    light = cam.R_head.T @ np.array([-0.3, -0.4, 1.0])  # kameradan (GL +z_cam), biraz alt-soldan
    light /= np.linalg.norm(light)
    shade = colors * (0.35 + 0.65 * np.clip(vn @ light, 0, 1))[:, None]
    img = np.empty((H, W, 3)); img[:] = BG
    zbuf = np.full((H, W), np.inf)
    for f in faces:
        p, z = uv[f], depth[f]
        x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x0 > x1 or y0 > y1:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        T = np.array([[p[0, 0] - p[2, 0], p[1, 0] - p[2, 0]], [p[0, 1] - p[2, 1], p[1, 1] - p[2, 1]]])
        if abs(np.linalg.det(T)) < 1e-9:
            continue
        ab = np.linalg.solve(T, np.stack([xs.ravel() - p[2, 0], ys.ravel() - p[2, 1]]))
        b = np.vstack([ab, 1 - ab.sum(0)])
        ins = (b >= -1e-6).all(0)
        if not ins.any():
            continue
        b = b[:, ins]
        zz = b.T @ z
        px, py = xs.ravel()[ins].astype(int), ys.ravel()[ins].astype(int)
        closer = zz < zbuf[py, px]
        px, py, zz, b = px[closer], py[closer], zz[closer], b[:, closer]
        zbuf[py, px] = zz
        img[py, px] = b.T @ shade[f]
    return np.clip(img, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BACKEND.parent / "data/synth/s01")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--size", type=int, nargs=2, default=(1024, 768), help="H W")
    ap.add_argument("--yaws", type=float, nargs=2, default=(45.0, -45.0), help="right45 left45 yaw (derece)")
    ap.add_argument("--profile", action="store_true", help="right90/left90 de render et (1920x1080, ayrı odak)")
    ap.add_argument("--nose", type=float, default=0.0, help="burun tümsek genliği (mm, std); β ile ifade edilemeyen kişisel burun")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    flame = load_flame(BACKEND / "assets")
    beta = np.zeros(300, np.float32)
    beta[:20] = rng.normal(0, 1.0, 20)
    with torch.no_grad():
        V = flame(shape=torch.as_tensor(beta, device=flame.device)[None])
        V = (V - flame.eye_midpoint(V)[:, None])[0].cpu().numpy().astype(np.float64)
    if args.nose > 0:
        V = V + nose_bumps(flame, V, rng, args.nose * 1e-3)
    colors = vertex_colors(flame, V)
    H, W = args.size
    f = 1.2 * max(H, W)
    truth = {"beta": beta.tolist(), "cameras": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    for view, yaw in {"front": 0.0, "right45": args.yaws[0], "left45": args.yaws[1]}.items():
        from scipy.spatial.transform import Rotation

        R = Rotation.from_rotvec(_rvec_from_euler(yaw, rng.normal(0, 3), rng.normal(0, 2))).as_matrix()
        cam = Camera.from_head_pose(R, np.array([rng.normal(0, 0.005), -0.015, -0.6]), f, (H, W))
        Image.fromarray(render(V, flame.faces, colors, cam)).save(args.out / f"{view}.png")
        truth["cameras"][view] = cam.to_dict()
    truth["vertices"] = V.tolist()  # gerçek kafa (β + burun tümsekleri), normalize çerçeve
    if args.profile:
        from scipy.spatial.transform import Rotation

        Hp, Wp = 1920, 1080
        for view, yaw in {"right90": 90.0, "left90": -90.0}.items():
            yaw += rng.normal(0, 4)  # gerçek profil fotoğrafları tam 90° değildir
            R = Rotation.from_rotvec(_rvec_from_euler(yaw, rng.normal(0, 3), rng.normal(0, 2))).as_matrix()
            cam = Camera.from_head_pose(R, np.array([rng.normal(0, 0.01), 0.0, -0.7]), 1.0 * Hp, (Hp, Wp))
            Image.fromarray(render(V, flame.faces, colors, cam)).save(args.out / f"{view}.png")
            truth["cameras"][view] = cam.to_dict()
    (args.out / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    print("Yazıldı:", args.out)


if __name__ == "__main__":
    main()
