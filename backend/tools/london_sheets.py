"""London Set test çıktıları → karşılaştırma sayfaları (debug/london/, gitignore; resimler commit edilmez).

Sahibi: A. Girdi: data/london/<id>/ (tools/london_prepare.py) ve run_test_set.py çıktısı (varsayılan outputs/london).
- <id>.jpg : sağ profil foto | model +90° | ön foto | model 0° | sol profil foto | model −90° (dokulu)
- noses_profile.jpg : 20 modelin burnu sağ profilde, gri gölgeli, AYNI metrik ölçekte, nasion hizalı
  (+ tüm silüetlerin üst üste çizimi) → burunlar kişiden kişiye yeterince farklı mı?
- table.md : MediaPipe yaw (görünüm başına), burun ölçüleri (mm) ve Ava256 gerçek dağılımıyla yayılım karşılaştırması
Kullanım (backend/ içinden): ../venv/Scripts/python tools/london_sheets.py [--out ../outputs/london] [--debug ../debug/london]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / "tools")]

import benchmark_nose as bn  # noqa: E402
from robustness import H, W, _server_image, label, photo_tile, render_glb  # noqa: E402

DATA = BACKEND.parent / "data" / "london"
DEBUG = BACKEND.parent / "debug" / "london"
VIEW_ORDER = ("front", "right45", "left45", "right90", "left90")
PX_PER_MM = 6.0
BOX = (-20.0, 45.0, -70.0, 15.0)  # z (ileri) min/maks, y min/maks — nasion'a göre mm
MEASURES = ("length", "alar_width", "tip_projection", "hump")


def load_vertices(glb: Path) -> np.ndarray:
    import trimesh

    V = np.asarray(trimesh.load(glb, force="mesh", process=False).vertices)[:5023]  # ilk 5023 = FLAME sırası
    return V * 1000.0  # mm


def gray_profile(V: np.ndarray, F: np.ndarray, nasion: np.ndarray) -> np.ndarray:
    """Sağ profil (kişinin sağ yanağı kameraya), ortografik, nasion'a göre sabit kutu, Lambert gölge."""
    zmin, zmax, ymin, ymax = BOX
    w, h = int((zmax - zmin) * PX_PER_MM), int((ymax - ymin) * PX_PER_MM)
    P = V - nasion
    u = (P[:, 2] - zmin) * PX_PER_MM  # ileri → sağa
    v = (ymax - P[:, 1]) * PX_PER_MM
    depth = P[:, 0]  # −x (kişinin sağı) kameraya yakın → küçük x önde
    img = np.full((h, w), 235.0)
    zb = np.full((h, w), np.inf)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.7, 0.4, 0.6])
    light /= np.linalg.norm(light)
    shade = 60 + 175 * np.clip(np.abs(n @ light), 0, 1)
    for k, tri in enumerate(F):
        if n[k, 0] > 0.05:  # arka yüz
            continue
        p = np.stack([u[tri], v[tri]], 1)
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [w - 1, h - 1])
        if x0 > x1 or y0 > y1:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        Tm = np.array([[p[0, 0] - p[2, 0], p[1, 0] - p[2, 0]], [p[0, 1] - p[2, 1], p[1, 1] - p[2, 1]]])
        if abs(np.linalg.det(Tm)) < 1e-9:
            continue
        ab = np.linalg.solve(Tm, np.stack([xs.ravel() - p[2, 0], ys.ravel() - p[2, 1]]))
        b = np.vstack([ab, 1 - ab.sum(0)])
        ins = (b >= -1e-6).all(0)
        if not ins.any():
            continue
        zz = b[:, ins].T @ depth[tri]
        px, py = xs.ravel()[ins].astype(int), ys.ravel()[ins].astype(int)
        c = zz < zb[py, px]
        zb[py[c], px[c]] = zz[c]
        img[py[c], px[c]] = shade[k]
    return img.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BACKEND.parent / "outputs" / "london")
    ap.add_argument("--debug", type=Path, help="sayfaların yazılacağı klasör (varsayılan ../debug/london; ör. ../debug/london_dense)")
    a = ap.parse_args()
    global DEBUG
    DEBUG = a.debug or DEBUG
    from app.fit import _models

    flame, lm = _models(BACKEND / "assets")
    F = np.asarray(flame.faces)
    A = bn.load_anchors()
    DEBUG.mkdir(parents=True, exist_ok=True)
    timing = {}
    if (a.out / "timing.csv").exists():
        import csv

        timing = {r["person"]: r for r in csv.DictReader(open(a.out / "timing.csv", encoding="utf-8"))}
    rows, profiles, outlines = [], [], []
    people = sorted(p.name for p in a.out.iterdir() if (p / "head.glb").exists())
    for pid in people:
        imgs = {v: _server_image(DATA / pid / f"{v}.jpg") for v in VIEW_ORDER}
        yaw = {v: (None if im is None or (d := lm.detect(im)) is None else d.yaw) for v, im in imgs.items()}
        glb = a.out / pid / "head.glb"
        tiles = [label(photo_tile(imgs["right90"]), "foto sag 90"), label(render_glb(glb, 90), "model +90"),
                 label(photo_tile(imgs["front"]), "foto on"), label(render_glb(glb, 0), "model 0"),
                 label(photo_tile(imgs["left90"]), "foto sol 90"), label(render_glb(glb, -90), "model -90")]
        sheet = np.hstack(tiles)
        cv2.putText(sheet, pid, (W * 6 - 120, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 200), 3)
        cv2.imwrite(str(DEBUG / f"{pid}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        V = load_vertices(glb)
        m = bn.nose_measures(V, np.eye(3), A)
        g = gray_profile(V, F, V[A["nasion"]])
        profiles.append((pid, g, m))
        outlines.append(g < 230)
        warn = json.loads((a.out / pid / "response.json").read_text(encoding="utf-8")).get("warnings", [])
        rows.append((pid, timing.get(pid, {}).get("status", "?"), timing.get(pid, {}).get("wall_s", "?"), yaw, m, warn))
        print(pid, " ".join(f"{v} {'—' if y is None else f'{y:+.0f}'}" for v, y in yaw.items()), flush=True)

    # burun sayfası: 2 sıra × 10, aynı ölçek; son kutu = tüm silüetlerin kenarları üst üste
    tiles = []
    for pid, g, m in profiles:
        t = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        cv2.putText(t, pid, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
        cv2.putText(t, f"L{m['length']:.0f} P{m['tip_projection']:.0f} W{m['alar_width']:.0f}", (6, t.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(t)
    over = np.full_like(tiles[0], 255)
    rng = np.random.default_rng(0)
    for mask in outlines:
        edge = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150) > 0
        over[edge] = rng.integers(0, 200, 3)
    cv2.putText(over, "hepsi ust uste", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    tiles.append(over)
    cols = 7
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(str(DEBUG / "noses_profile.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Ava256 gerçek (GT) dağılımı: aynı ölçüler
    gt = []
    for p in sorted(x for x in bn.ROOT.iterdir() if (x / "gt.json").exists()):
        G = np.asarray(json.loads((p / "gt.json").read_text())["vertices_world_mm"])
        Rh, _ = bn.head_frame(flame, G)
        gt.append(bn.nose_measures(G, Rh, A))
    ours = np.array([[m[q] for q in MEASURES] for _, _, m in profiles])
    real = np.array([[m[q] for q in MEASURES] for m in gt])
    lines = ["| id | durum | sn | " + " | ".join(f"yaw {v}" for v in VIEW_ORDER) + " | uzunluk | kanat | çıkıklık | uyarılar |",
             "|---|---|---|" + "---|" * len(VIEW_ORDER) + "---|---|---|---|"]
    for pid, st, s, yaw, m, warn in rows:
        lines.append(f"| {pid} | {st} | {s} | " + " | ".join("—" if yaw[v] is None else f"{yaw[v]:+.0f}" for v in VIEW_ORDER)
                     + f" | {m['length']:.1f} | {m['alar_width']:.1f} | {m['tip_projection']:.1f} | {'; '.join(warn) or '—'} |")
    lines += ["", "| ölçü (mm) | model ort ± std (London 20) | min–maks | Ava256 GT ort ± std (36) | std oranı model/GT |", "|---|---|---|---|---|"]
    for j, q in enumerate(MEASURES):
        lines.append(f"| {q} | {ours[:, j].mean():.1f} ± {ours[:, j].std():.1f} | {ours[:, j].min():.1f}–{ours[:, j].max():.1f} | "
                     f"{real[:, j].mean():.1f} ± {real[:, j].std():.1f} | {ours[:, j].std() / real[:, j].std():.2f} |")
    (DEBUG / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-(len(MEASURES) + 2):]))
    print(f"→ {DEBUG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
