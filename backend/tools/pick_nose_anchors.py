"""Ortalama FLAME kafasında burun anchor vertex'lerini OTOMATİK seçer → backend/app/nose_anchors.json.

Sahibi: A. Kullanım: python backend/tools/pick_nose_anchors.py
Çıktı: backend/app/nose_anchors.json (yalnızca vertex indeksleri — FLAME verisi içermez, commit edilir)
       debug/nose_anchors.png (ön + profil + alt, anchor'lar etiketli; debug/ git'e girmez)

FLAME topolojisi sabit → anchor'lar bir kez seçilir; konumları her kişide fit edilmiş mesh'ten okunur.
Kurallar (ortalama kafa, orijin gözlerin ortası, metre, Y yukarı, Z öne, +X kişinin solu):
  orta hat       : |x| < 0.8 mm, dışa bakan (n_z > 0.2) vertex'ler (profil eğrisi)
  pronasale      : burun maskesi ∩ orta hat, en büyük Z
  nasion         : orta hatta glabella (y ≈ +20 mm) → pronasale kirişinin EN ALTINDA kalan nokta (en derin)
  rhinion        : orta hatta nasion → pronasale yüksekliğinin %45'i (kemik–kıkırdak sırt geçişi)
  supratip       : aynı, %80 (uç üstü)
  subnasale      : burun maskesi ∩ orta hat, en küçük Y (columella–dudak birleşimi)
  columella      : pronasale → subnasale profil yay uzunluğunun %60'ı
  alare_l/r      : burun maskesi, subnasale'nin 3 mm altı…14 mm üstü, yana bakan (n_x > 0.6), en büyük |x|
  alar_crease_l/r: alare'nin ±6 mm yüksekliğinde, |x| > |x_alare| − 4 mm, en arkadaki (en küçük Z)
  alar_base_l/r  : |x| > 0.55·|x_alare|, yana bakan (n_x > 0.3), en alttaki (en küçük Y; kanat tabanı)
  tip_l/r        : pronasale ±4 mm yüksekliğinde, z > z_tip − 6 mm, n_x ≈ 0.7 (uç lobülünün yan sınırı,
                   önden görünen uç genişliği; kubbe içi noktalar ±4.7 mm'de −3 mm daralmayı %30+ sıkıştırır)
  dorsum_l/r     : rhinion ±1.5 mm yüksekliğinde, dışa bakan, n_x ≈ 0.5 (sırt çizgisi → yan duvar)
Sağ taraf (−X) sol tarafın ayna eşidir: karşılıklı en yakın ayna komşusu (< 1.5 mm; FLAME 2023 ortalaması
tam simetrik değil, burunda medyan 0.4 mm).
`midline`: nasion → subnasale orta hat profil vertex'leri (sapma aracı için orta hat eğrisi x(y)).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.flame_model import FlameModel  # noqa: E402

OUT_JSON = BACKEND / "app" / "nose_anchors.json"
DEBUG_DIR = BACKEND.parent / "debug"
MIRROR_TOL = 0.0015


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def mean_head(asset_dir: Path) -> tuple[FlameModel, np.ndarray]:
    fl = FlameModel(asset_dir, device="cpu")
    with torch.no_grad():
        V = fl()[0]
        V = (V - fl.eye_midpoint(V[None])[0]).numpy().astype(np.float64)
    return fl, V


def mirror_map(V: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    d, j = cKDTree(V).query(V * np.array([-1.0, 1.0, 1.0]))
    ok = (d < MIRROR_TOL) & (j[j] == np.arange(len(V)))  # karşılıklı
    return np.where(ok, j, -1)


def pick_anchors(V: np.ndarray, F: np.ndarray, nose: np.ndarray) -> dict[str, int]:
    N = vertex_normals(V, F)
    mir = mirror_map(V)
    in_nose = np.zeros(len(V), bool)
    in_nose[nose] = True
    mm = 1e-3
    mid = np.where((np.abs(V[:, 0]) < 0.8 * mm) & (N[:, 2] > 0.2))[0]
    midn = mid[in_nose[mid]]

    tip = int(midn[np.argmax(V[midn, 2])])
    yt, zt = V[tip, 1], V[tip, 2]
    sn = int(midn[np.argmin(V[midn, 1])])

    up = mid[(V[mid, 1] > yt + 10 * mm) & (V[mid, 1] < 30 * mm)]
    g = int(up[np.argmin(np.abs(V[up, 1] - 20 * mm))])
    cand = up[V[up, 1] < V[g, 1]]
    a, b = V[g, 1:], V[tip, 1:]
    chord_z = a[1] + (V[cand, 1] - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    nasion = int(cand[np.argmax(chord_z - V[cand, 2])])

    def along(frac: float) -> int:
        y = V[nasion, 1] + frac * (yt - V[nasion, 1])
        c = mid[(V[mid, 1] < V[nasion, 1]) & (V[mid, 1] > yt)]
        return int(c[np.argmin(np.abs(V[c, 1] - y))])

    rhinion, supratip = along(0.45), along(0.80)

    prof = midn[(V[midn, 1] <= yt) & (V[midn, 1] >= V[sn, 1])]
    prof = prof[np.argsort(-V[prof, 1])]
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(V[prof], axis=0), axis=1))]
    columella = int(prof[np.argmin(np.abs(seg - 0.6 * seg[-1]))])

    left = in_nose & (V[:, 0] > 2 * mm)
    ys = V[sn, 1]
    c = np.where(left & (V[:, 1] > ys - 3 * mm) & (V[:, 1] < ys + 14 * mm) & (N[:, 0] > 0.6))[0]
    alare = int(c[np.argmax(V[c, 0])])
    xa, ya = V[alare, 0], V[alare, 1]
    c = np.where(left & (V[:, 0] > xa - 4 * mm) & (np.abs(V[:, 1] - ya) < 6 * mm))[0]
    crease = int(c[np.argmin(V[c, 2])])
    c = np.where(left & (V[:, 0] > 0.55 * xa) & (N[:, 0] > 0.3))[0]
    base = int(c[np.argmin(V[c, 1])])
    c = np.where((V[:, 0] > 1 * mm) & (np.abs(V[:, 1] - yt) < 4 * mm) & (V[:, 2] > zt - 6 * mm) & in_nose)[0]
    tip_l = int(c[np.argmin(np.abs(N[c, 0] - 0.7))])
    c = np.where(left & (np.abs(V[:, 1] - V[rhinion, 1]) < 1.5 * mm) & (N[:, 2] > 0.2))[0]
    dorsum = int(c[np.argmin(np.abs(N[c, 0] - 0.5))])

    prof = mid[(V[mid, 1] <= V[nasion, 1]) & (V[mid, 1] >= V[sn, 1])]
    midline = [int(i) for i in prof[np.argsort(-V[prof, 1])]]
    out = {"nasion": nasion, "rhinion": rhinion, "supratip": supratip, "pronasale": tip, "columella": columella,
           "subnasale": sn}
    for name, i in (("alare", alare), ("alar_crease", crease), ("alar_base", base), ("tip", tip_l), ("dorsum", dorsum)):
        if mir[i] < 0:
            raise RuntimeError(f"{name}: ayna eşi bulunamadı (vertex {i})")
        out[f"{name}_l"], out[f"{name}_r"] = i, int(mir[i])  # +X = kişinin solu
    return out, midline


# ----------------------------------------------------------------------------- debug render
VIEWS = {"front": (0.0, 0.0), "profile": (90.0, 0.0), "bottom": (0.0, -65.0)}  # (yaw, pitch) derece


def view_camera(V: np.ndarray, center: np.ndarray, view: str, size: int = 520, fov_m: float = 0.085):
    """Burun merkezine bakan yakın kamera (profil = kişinin sağı, yaw +90; alt = aşağıdan)."""
    from scipy.spatial.transform import Rotation

    from app.fit import Camera, _rvec_from_euler

    yaw, pitch = VIEWS[view]
    R = Rotation.from_rotvec(_rvec_from_euler(yaw, pitch, 0.0)).as_matrix()
    dist = 0.6
    t = -(R @ center) + np.array([0.0, 0.0, -dist])
    return Camera.from_head_pose(R, t, size * dist / fov_m, (size, size))


def render_views(V: np.ndarray, F: np.ndarray, colors: np.ndarray, center: np.ndarray, views=("front", "profile", "bottom"),
                 size: int = 520, labels: dict[str, int] | None = None) -> np.ndarray:
    import cv2

    from render_synthetic import render

    tiles = []
    for v in views:
        cam = view_camera(V, center, v, size)
        img = np.ascontiguousarray(render(V, F, colors, cam)[..., ::-1])  # → BGR
        if labels:
            uv = cam.project(V)
            Xc = V @ cam.R.T + cam.t
            N = vertex_normals(V, F)
            facing = (N @ cam.R.T * Xc).sum(1) < 0
            for name, i in labels.items():
                if not facing[i]:
                    continue
                x, y = np.round(uv[i]).astype(int)
                cv2.circle(img, (x, y), 4, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(img, name, (x + 5, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img, name, (x + 5, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, v, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    return np.concatenate(tiles, 1)


def main() -> None:
    import cv2

    from render_synthetic import vertex_colors

    fl, V = mean_head(BACKEND / "assets")
    F = fl.faces
    anchors, midline = pick_anchors(V, F, fl.nose_mask)
    nose_len = float(np.linalg.norm(V[anchors["pronasale"]] - V[anchors["nasion"]]))
    doc = {
        "about": "FLAME 2023 Open ortalama kafasında otomatik seçilen burun anchor'ları (backend/tools/pick_nose_anchors.py). "
                 "Yalnızca vertex indeksleri; +X = kişinin solu (_l).",
        "anchors": anchors,
        "mean_nose_length_m": round(nose_len, 6),
        "midline": midline,
    }
    OUT_JSON.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for k, i in anchors.items():
        print(f"{k:14s} {i:5d}  {np.round(V[i] * 1000, 1)} mm  {'maske' if i in set(fl.nose_mask.tolist()) else 'MASKE DIŞI'}")
    print(f"orta hat: {len(midline)} vertex, nasion–pronasale {nose_len * 1000:.1f} mm")
    DEBUG_DIR.mkdir(exist_ok=True)
    center = (V[anchors["nasion"]] + V[anchors["subnasale"]]) / 2
    img = render_views(V, F, vertex_colors(fl, V), center, labels=anchors)
    cv2.imwrite(str(DEBUG_DIR / "nose_anchors.png"), img)
    print("Yazıldı:", OUT_JSON, "ve", DEBUG_DIR / "nose_anchors.png")


if __name__ == "__main__":
    main()
