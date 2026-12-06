"""Burun aracı aralık taraması: her araç için uç değer, ortalama kafa + fit edilmiş kafalarda hangi değere kadar
"gerçek burun" kalıyor?

Sahibi: A. Kullanım:
  python backend/tools/nose_range_sweep.py --glb-dir outputs/tr_fill            # tüm araçlar, tablo
  python backend/tools/nose_range_sweep.py --glb-dir outputs/tr_fill --only tip_rotation --json out.json

Bir değer GEÇER, eğer her kafada:
  - en büyük kenar uzunluğu değişimi |L/L0 − 1| < STRETCH_MAX (%30),
  - ters dönen üçgen yok (yüz normali önce/sonra nokta çarpımı < 0),
  - yeni öz-kesişim yok (yer değiştiren üçgenlerin kenarları ↔ burun çevresindeki üçgenler; değer 0'daki
    sayıyla kıyaslanır, FLAME'in kendi kesişimleri sayılmaz).
Tarama 0'dan dışa doğru adım adım gider; ilk başarısız adımda durur (son geçen değer = sınır).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))
from app.nose_regions import TOOLS, _edges, apply_tools, build_nose_regions  # noqa: E402

STRETCH_MAX = 0.30
STEP = {"mm": 0.5, "deg": 1.0, "%": 10.0}
LIMIT = {"mm": 15.0, "deg": 45.0, "%": 100.0}


def load_heads(glb_dir: Path | None, names: list[str] | None) -> list[tuple[str, np.ndarray]]:
    from pick_nose_anchors import mean_head

    fl, V = mean_head(BACKEND / "assets")
    heads = [("mean", V)]
    if glb_dir:
        import trimesh

        for d in sorted(p for p in glb_dir.iterdir() if (p / "head.glb").exists()):
            if names and d.name not in names:
                continue
            m = trimesh.load(d / "head.glb", force="mesh", process=False)
            heads.append((d.name, np.asarray(m.vertices[:5023], dtype=np.float64)))
    return fl, heads


def _seg_tri_hits(P0: np.ndarray, P1: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Möller–Trumbore, eşleşmiş (n) segment ↔ üçgen; segment içinde kesişiyor mu."""
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    d = P1 - P0
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-15
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = P0 - T[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = np.einsum("ij,ij->i", d, q) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    eps = 1e-9
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


class Checker:
    """Tek kafa için gerilme / ters üçgen / öz-kesişim ölçümü."""

    def __init__(self, V: np.ndarray, F: np.ndarray, exclude_faces: np.ndarray, near: np.ndarray):
        self.V, self.F = V, np.asarray(F, np.int64)
        self.E = _edges(self.F)
        self.L0 = np.linalg.norm(V[self.E[:, 0]] - V[self.E[:, 1]], axis=1)
        self.n0 = self._normals(V)
        keep = np.ones(len(self.F), bool)
        keep[exclude_faces] = False
        self.cand_faces = np.where(keep & np.isin(self.F, near).all(1))[0]  # burun çevresi, göz küreleri hariç
        self.base_hits = None
        self.base_hits = self.intersections(V, self.cand_faces)

    def _normals(self, V):
        T = V[self.F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def intersections(self, V2: np.ndarray, moved_faces: np.ndarray) -> set:
        from scipy.spatial import cKDTree

        F, cf = self.F, self.cand_faces
        T = V2[F[cf]]
        cen = T.mean(1)
        rad = np.linalg.norm(T - cen[:, None], axis=2).max()
        tree = cKDTree(cen)
        E = _edges(F[moved_faces])
        P0, P1 = V2[E[:, 0]], V2[E[:, 1]]
        mid, half = (P0 + P1) / 2, np.linalg.norm(P1 - P0, axis=1) / 2
        hits = set()
        for i, nb in enumerate(tree.query_ball_point(mid, half + rad)):
            if not nb:
                continue
            nb = np.asarray(nb)
            fi = cf[nb]
            share = (F[fi] == E[i, 0]).any(1) | (F[fi] == E[i, 1]).any(1)
            fi = fi[~share]
            if not len(fi):
                continue
            h = _seg_tri_hits(np.repeat(P0[i:i + 1], len(fi), 0), np.repeat(P1[i:i + 1], len(fi), 0), V2[F[fi]])
            hits.update((int(E[i, 0]), int(E[i, 1]), int(f)) for f in fi[h])
        return hits

    def measure(self, V2: np.ndarray) -> dict:
        L = np.linalg.norm(V2[self.E[:, 0]] - V2[self.E[:, 1]], axis=1)
        stretch = float(np.abs(L / self.L0 - 1).max())
        moved = np.abs(V2 - self.V).max(1) > 1e-9
        mf = np.where(moved[self.F].any(1))[0]
        flips = int((np.einsum("ij,ij->i", self._normals(V2)[mf], self.n0[mf]) < 0).sum())
        new_x = len(self.intersections(V2, np.intersect1d(mf, self.cand_faces)) - self.base_hits) if len(mf) else 0
        return {"stretch": stretch, "flips": flips, "new_intersections": new_x}


def ok(m: dict) -> bool:
    return m["stretch"] < STRETCH_MAX and m["flips"] == 0 and m["new_intersections"] == 0


def sweep(tool_id: str, ctx: list, sign: int) -> tuple[float, dict, str]:
    """Bir yöne tarama → (son geçen değer, o değerdeki en kötü ölçüm, sınırlayan neden)."""
    spec = next(t for t in TOOLS if t.id == tool_id)
    step, lim = STEP[spec.unit], LIMIT[spec.unit]
    last, worst_last, why = 0.0, {"stretch": 0.0, "flips": 0, "new_intersections": 0, "head": "-"}, f"tarama sınırı {lim:g}"
    v = step
    while v <= lim + 1e-9:
        val = sign * v
        worst = {"stretch": 0.0, "flips": 0, "new_intersections": 0, "head": "-"}
        fail = None
        for name, V, R, chk in ctx:
            m = chk.measure(apply_tools(V, R, {tool_id: val}))
            if m["stretch"] > worst["stretch"]:
                worst.update(stretch=m["stretch"], head=name)
            worst["flips"] += m["flips"]
            worst["new_intersections"] += m["new_intersections"]
            if not ok(m) and fail is None:
                fail = (name, m)
        if fail:
            name, m = fail
            why = ("gerilme" if m["stretch"] >= STRETCH_MAX else "ters üçgen" if m["flips"] else "öz-kesişim") + \
                f" @{val:+g} ({name}: %{100 * m['stretch']:.0f}, flip {m['flips']}, kesişim {m['new_intersections']})"
            break
        last, worst_last = val, worst
        v += step
    return last, worst_last, why


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb-dir", type=Path)
    ap.add_argument("--heads", nargs="*", help="yalnızca bu klasör adları (ör. p01 p03)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    fl, heads = load_heads(args.glb_dir, args.heads)
    F = fl.faces
    eyes = np.concatenate([np.where(np.isin(F, fl.masks[k]).any(1))[0] for k in ("left_eyeball", "right_eyeball")])
    ctx = []
    for name, V in heads:
        R = build_nose_regions(V, F)
        A = R["landmarks"]
        near = np.where(np.linalg.norm(V - V[A["pronasale"]], axis=1) < 0.06)[0]
        ctx.append((name, V, R, Checker(V, F, eyes, near)))
        print(f"{name}: taban kesişim {len(ctx[-1][3].base_hits)}", flush=True)

    rows = []
    for spec in TOOLS:
        if args.only and spec.id not in args.only:
            continue
        lo = sweep(spec.id, ctx, -1) if spec.min < 0 else (0.0, {"stretch": 0.0}, "tek yönlü (0)")
        hi = sweep(spec.id, ctx, +1)
        rows.append({"tool": spec.id, "unit": spec.unit, "old": [spec.min, spec.max], "geo": [lo[0], hi[0]],
                     "stretch": [round(lo[1]["stretch"], 3), round(hi[1]["stretch"], 3)], "why": [lo[2], hi[2]]})
        r = rows[-1]
        print(f"{spec.id:16s} eski [{spec.min:+g}, {spec.max:+g}] {spec.unit:3s} → geometri sınırı [{lo[0]:+g}, {hi[0]:+g}]"
              f"  gerilme %{100 * lo[1]['stretch']:.0f}/%{100 * hi[1]['stretch']:.0f}  | {lo[2]} | {hi[2]}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
