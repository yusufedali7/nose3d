"""Değerlendirme: sentetik (gerçek kafaya göre burun hatası) + gerçek held-out (yan görünümde burun noktası izdüşümü)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

BACK = Path("C:/nose3d/backend")
sys.path[:0] = [str(BACK), str(BACK / "tools"), str(Path(__file__).parent)]
from app.fit import _models, fit_detections, landmark_weights  # noqa: E402
from app.landmarks import load_image  # noqa: E402
from robustness import _server_image  # noqa: E402
import nose_tri as nt  # noqa: E402

MP_4 = [1, 3, 4, 5, 6, 44, 45, 47, 51, 79, 114, 115, 122, 126, 131, 134, 174, 188, 195, 196, 197, 198, 209, 217, 218,
        220, 236, 237, 239, 248, 274, 275, 277, 281, 309, 343, 344, 351, 355, 360, 363, 399, 412, 419, 420, 429, 437,
        438, 440, 456, 457, 458, 459]
MP_3 = [19, 20, 59, 94, 125, 141, 166, 238, 241, 242, 250, 289, 354, 370, 392, 461, 462]
IDX = sorted(MP_4 + MP_3)
ANCH = json.loads((BACK / "app/nose_anchors.json").read_text())["anchors"]
flame, lm = _models(BACK / "assets")
F = np.asarray(flame.faces)
FACE, NOSE = flame.masks["face"], flame.masks["nose"]


def metrics(V):
    a = {k: V[i] for k, i in ANCH.items()}
    return {"length": np.linalg.norm(a["nasion"] - a["pronasale"]), "projection": a["pronasale"][2] - a["subnasale"][2],
            "alar_width": np.linalg.norm(a["alare_l"] - a["alare_r"]),
            "hump": a["rhinion"][2] - 0.5 * (a["nasion"][2] + a["pronasale"][2])}


def scale_to(V, T):
    return (V[FACE] * T[FACE]).sum() / (V[FACE] ** 2).sum()


def synthetic(dirs, w_data, steps):
    rows = []
    for d in dirs:
        T = np.array(json.loads((d / "truth.json").read_text())["vertices"])
        imgs = {v: load_image(d / f"{v}.png") for v in ["front", "right45", "left45"]}
        dets = {v: x for v, i in imgs.items() if (x := lm.detect(i)) is not None}
        fit = fit_detections(flame, dets)
        rep = {}
        t0 = time.perf_counter()
        V1 = nt.refine(flame, fit.vertices, dets, fit.cameras, IDX, report=rep, w_data=w_data, steps=steps)
        ms = (time.perf_counter() - t0) * 1000
        out = {"name": d.name, "ms": ms, "rep": rep}
        for tag, V in (("before", fit.vertices), ("after", V1)):
            k = scale_to(V, T)
            out[tag] = 1000 * np.linalg.norm(k * V[NOSE] - T[NOSE], axis=1).mean()
            m, mt = metrics(k * V), metrics(T)
            out[tag + "_m"] = {n: 1000 * abs(m[n] - mt[n]) for n in m}
        rows.append(out)
        print(f"{d.name}: burun {out['before']:.2f} → {out['after']:.2f} mm | nokta {rep.get('n_used')} | "
              f"{ms:.0f} ms | maks δ {rep.get('max_offset_mm', 0):.1f} | "
              + " ".join(f"{n} {out['before_m'][n]:.1f}→{out['after_m'][n]:.1f}" for n in out["before_m"]))
    b, a = np.mean([r["before"] for r in rows]), np.mean([r["after"] for r in rows])
    print(f"SENTETİK ORTALAMA {b:.2f} → {a:.2f} mm, kötüleşen {sum(r['after'] > r['before'] for r in rows)}/{len(rows)}")
    for n in rows[0]["before_m"]:
        print(f"  {n}: {np.mean([r['before_m'][n] for r in rows]):.2f} → {np.mean([r['after_m'][n] for r in rows]):.2f} mm")
    return rows


def iris_mm_per_px(det):
    p = det.points478
    return 11.7 / max(np.linalg.norm(p[470] - p[472]), np.linalg.norm(p[475] - p[477]))


def heldout(person, w_data, steps):
    """front/±45 ile fit + üçgenleme → yan (±55–63°) görünümde burun noktalarının izdüşüm hatası."""
    views = ["front", "right45", "left45", "right90", "left90"]
    imgs = {v: _server_image(Path(f"C:/nose3d/data/dev/{person}/{v}.jpeg")) for v in views}
    dets = {v: d for v, i in imgs.items() if (d := lm.detect(i)) is not None}
    side = [v for v in ("right90", "left90") if v in dets]
    base = ["front", "right45", "left45"]
    fit3 = fit_detections(flame, dets, views=base)
    rep = {}
    V1 = nt.refine(flame, fit3.vertices, dets, fit3.cameras, IDX, views=base, report=rep, w_data=w_data, steps=steps)
    nose_l = landmark_weights(flame) >= 3.0
    band = nt.NoseBand(flame, fit3.vertices, NOSE)
    faces_sub = np.where(np.isin(F, band.idx).all(1))[0]
    ftri, bary = nt.correspondences(fit3.vertices, F, fit3.cameras["front"], dets["front"].points478[IDX], faces_sub)
    ok = ftri >= 0
    res = {"person": person, "rep": rep, "side": {}}
    for h in side:  # yan kamera: şekil dondurulmuş, burun landmark'ları HARİÇ poz fit'i (burun kameraya emilmez)
        cam = fit_detections(flame, {h: dets[h]}, shape=fit3.shape, lmk_mask=~nose_l).cameras[h]
        vn = nt.vertex_normals(fit3.vertices, F)
        S0 = (fit3.vertices[F[np.maximum(ftri, 0)]] * bary[:, :, None]).sum(1)
        vis = np.zeros(len(IDX), bool)
        vis[ok] = nt.visible(fit3.vertices, F, vn, S0[ok], ftri[ok], bary[ok], cam)
        obs = dets[h].points478[IDX]
        mmpp = iris_mm_per_px(dets[h])
        e = {}
        for tag, V in (("before", fit3.vertices), ("after", V1)):
            S = (V[F[np.maximum(ftri, 0)]] * bary[:, :, None]).sum(1)
            err = np.linalg.norm(cam.project(S) - obs, axis=1)[vis]
            e[tag] = (float(err.mean()), float(err.mean() * mmpp))
        res["side"][h] = {"n": int(vis.sum()), "yaw": cam.yaw_deg, **e}
        print(f"{person} {h} (fit yaw {cam.yaw_deg:+.0f}°, {vis.sum()} nokta): {e['before'][0]:.2f} → {e['after'][0]:.2f} px "
              f"({e['before'][1]:.2f} → {e['after'][1]:.2f} mm) | üçgenlenen {rep.get('n_used')} | {rep.get('ms')} ms")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", type=Path, nargs="*", default=[])
    ap.add_argument("--heldout", nargs="*", default=[])
    ap.add_argument("--w", type=float, default=nt.W_DATA)
    ap.add_argument("--steps", type=int, default=150)
    a = ap.parse_args()
    if a.synth:
        synthetic(a.synth, a.w, a.steps)
    for p in a.heldout:
        heldout(p, a.w, a.steps)
