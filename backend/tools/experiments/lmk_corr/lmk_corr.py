"""Landmark başına düzeltme (MediaPipe noktası ↔ FLAME embedding noktası sistematik kayması), Ava256 ile.

Sahibi: A. Veri: data/benchmark/ava256 (CC BY-NC 4.0, yalnızca değerlendirme/kalibrasyon; depoda yok).

1) Her denekte düzeltmesiz fit → hizalama (yüz − burun, Umeyama) → landmark başına 3B artık
   r = fit landmark − GT landmark (kafa çerçevesi, mm; x kişinin solu, y yukarı, z ileri).
2) Landmark başına: ortalama μ, yayılım s = RMS‖r_i − μ‖, tutarlılık c = ‖μ‖ / s, işaret tutarlılığı
   (r_i·μ̂ > 0 oranı), eski 16 / yeni 20 denek ortalamaları arasındaki fark (kitle kararlılığı).
3) Seçim: yalnızca c ≥ τ olan landmark'lar düzeltilir (δ = α·μ, fit çerçevesine çevrilmiş); diğerleri 0.
   Yayılımı yüksek (denekten deneğe değişen) landmark'lar böylece dışarıda kalır.
4) K katlı CV: μ, s ve seçim YALNIZCA eğitim katlarından; test deneği düzeltmeyle yeniden fit edilir.
   Kapı: ortalama burun hatası iyileşir, yüz hatası kötüleşmez, > 0.3 mm kötüleşen ≤ %20 denek,
   hiçbir denek > 0.5 mm kötüleşmez.

Kullanım (backend/ içinden):
    ../venv/Scripts/python tools/experiments/lmk_corr/lmk_corr.py            # artık + tablo + CV
    ../venv/Scripts/python tools/experiments/lmk_corr/lmk_corr.py --write τ α # tüm deneklerden dosya yaz
Çıktı: debug/lmk_corr/ (residuals.npz, spread.csv, cv.json, report.md); --write → app/lmk_correction.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))

import benchmark_nose as bn  # noqa: E402

OUT = BACKEND.parent / "debug" / "lmk_corr"
TAUS = [0.0, 0.5, 1.0, 1.5, 2.0]
ALPHAS = [0.5, 1.0]
K = 6
SEED = 0
WORSE_MM, WORSE_FRAC, HARD_WORSE_MM = 0.3, 0.20, 0.5


def lmk_points(flame, V: np.ndarray) -> np.ndarray:
    tri = flame.lmk_faces.cpu().numpy()
    bary = flame.lmk_bary.cpu().numpy().astype(np.float64)
    return np.einsum("lkc,lk->lc", V[tri], bary)


def regions(flame) -> list[str]:
    tri = flame.lmk_faces.cpu().numpy()
    out = []
    for t in tri:
        name = "diğer"
        for m, lab in (("nose", "burun"), ("lips", "ağız"), ("eye_region", "göz")):
            if np.isin(t, flame.masks[m]).all():
                name = lab
                break
        out.append(name)
    return out


def residuals(flame, V, G, Rh, A):
    """→ (r_head_mm (105,3), r_fit_mm (105,3), evaluate sonucu). r_fit: fit çerçevesinde (düzeltme bu çerçevede)."""
    res = bn.evaluate(flame, V, G, Rh, A)
    s, R, _ = res["sRt"]
    r_world = lmk_points(flame, res["aligned"]) - lmk_points(flame, G)
    r_head = r_world @ Rh  # Rh.T @ r
    r_fit = 1000.0 * (r_world @ R) / s  # R.T @ r / s → fit birimi (m) → mm
    return r_head, r_fit, res


def stats(r: np.ndarray) -> dict:
    """r: (n, 105, 3) → landmark başına istatistik."""
    mu = r.mean(0)
    dev = r - mu
    spread = np.sqrt((dev ** 2).sum(-1).mean(0))
    norm = np.linalg.norm(mu, axis=1)
    c = norm / np.maximum(spread, 1e-9)
    sign = ((r * (mu / np.maximum(norm, 1e-9)[:, None])).sum(-1) > 0).mean(0)
    return {"mu": mu, "spread": spread, "norm": norm, "c": c, "sign": sign, "axis_std": r.std(0)}


def offsets(st_fit: dict, st_head: dict, tau: float, alpha: float) -> np.ndarray:
    """(105,3) metre, fit çerçevesi. Seçim kafa çerçevesindeki tutarlılığa göre (gerçek mm)."""
    keep = st_head["c"] >= tau
    # model landmark'ı L+δ fit edilir; fit landmark'ı GT'den μ kadar kaymışsa δ = +μ (bkz. modül notu)
    return np.where(keep[:, None], alpha * st_fit["mu"], 0.0) / 1000.0, keep


def summarize(rows: dict, base: dict) -> dict:
    names = list(base)
    d = np.array([rows[k]["nose_mean"] - base[k]["nose_mean"] for k in names])
    df = np.array([rows[k]["face_mean"] - base[k]["face_mean"] for k in names])
    mabs = {q: float(np.mean([abs(rows[k]["measures"][q]) for k in names]))
            for q in ("length", "alar_width", "tip_projection", "hump")}
    return {"nose": float(np.mean([rows[k]["nose_mean"] for k in names])),
            "face": float(np.mean([rows[k]["face_mean"] for k in names])),
            "d_nose": float(d.mean()), "d_face": float(df.mean()), "worst": float(d.max()),
            "n_worse": int((d > WORSE_MM).sum()), "n_better": int((d < -WORSE_MM).sum()), "n": len(names), **mabs}


def gate(s: dict) -> bool:
    return (s["d_nose"] < 0 and s["d_face"] <= 0.02 and s["n_worse"] <= WORSE_FRAC * s["n"]
            and s["worst"] <= HARD_WORSE_MM)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", nargs=2, type=float, metavar=("TAU", "ALPHA"))
    ap.add_argument("--no-cv", action="store_true")
    a = ap.parse_args()

    from app import fit as fit_mod
    from app.fit import _models

    OUT.mkdir(parents=True, exist_ok=True)
    flame, lm = _models(BACKEND / "assets")
    A = bn.load_anchors()
    subjects = sorted(p for p in bn.ROOT.iterdir() if (p / "gt.json").exists())
    print(f"{len(subjects)} denek")
    data, r_head, r_fit, base = {}, [], [], {}
    t0 = time.perf_counter()
    for p in subjects:
        gt = json.loads((p / "gt.json").read_text())
        G = np.asarray(gt["vertices_world_mm"])
        Rh, _ = bn.head_frame(flame, G)
        fit, dets, _, _ = bn.fit_subject(flame, lm, p)  # NOSE3D_LMK_CORRECTION boş olmalı
        rh, rf, res = residuals(flame, fit.vertices, G, Rh, A)
        data[p.name] = (dets, G, Rh)
        r_head.append(rh)
        r_fit.append(rf)
        base[p.name] = res
    names = [p.name for p in subjects]
    r_head, r_fit = np.stack(r_head), np.stack(r_fit)
    print(f"düzeltmesiz fit'ler {time.perf_counter() - t0:.0f} s")
    np.savez(OUT / "residuals.npz", names=np.array(names), r_head=r_head, r_fit=r_fit)

    # ------------------------------------------------------------------ yayılım tablosu (tüm denekler)
    reg = regions(flame)
    mp_idx = flame.mp_landmark_indices
    st = stats(r_head)
    cohort = json.loads((OUT / "cohort.json").read_text()) if (OUT / "cohort.json").exists() else None
    if cohort is None:  # ilk 16 (önceki benchmark) / yeni 20: dosya tarihine göre değil, prepare sırasına göre
        cohort = {"old": [n for n in names if n in set(json.loads((BACKEND.parent / "debug" / "benchmark_nose" / "report.json")
                                                                   .read_text()).get("baseline", {}))]}
        (OUT / "cohort.json").write_text(json.dumps(cohort, indent=1))
    old = np.array([n in set(cohort["old"]) for n in names])
    drift = (np.linalg.norm(r_head[old].mean(0) - r_head[~old].mean(0), axis=1)
             if old.any() and (~old).any() else np.full(105, np.nan))
    with open(OUT / "spread.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "mp_index", "bölge", "mu_x", "mu_y", "mu_z", "|mu|", "yayılım", "std_x", "std_y", "std_z",
                    "tutarlılık_c", "işaret", "eski16_yeni20_fark"])
        for k in range(105):
            w.writerow([k, int(mp_idx[k]), reg[k], *np.round(st["mu"][k], 2), round(st["norm"][k], 2),
                        round(st["spread"][k], 2), *np.round(st["axis_std"][k], 2), round(st["c"][k], 2),
                        round(st["sign"][k], 2), round(float(drift[k]), 2)])
    print(f"yayılım tablosu → {OUT / 'spread.csv'} (eski {int(old.sum())} / yeni {int((~old).sum())} denek)")

    if a.write:
        tau, alpha = a.write
        off, keep = offsets(stats(r_fit), st, tau, alpha)
        dst = BACKEND / "app" / "lmk_correction.json"
        dst.write_text(json.dumps({
            "source": "RealDenseFace-Ava256 (CC BY-NC 4.0), tools/experiments/lmk_corr/lmk_corr.py",
            "subjects": len(names), "tau": tau, "alpha": alpha, "kept": [int(i) for i in np.where(keep)[0]],
            "frame": "fit kafa çerçevesi (x sol, y yukarı, z ileri), mm", "offsets_mm": np.round(off * 1000, 3).tolist()},
            indent=1), encoding="utf-8")
        print(f"yazıldı → {dst}: {int(keep.sum())}/105 landmark")
        return 0
    if a.no_cv:
        return 0

    # ------------------------------------------------------------------ CV
    rng = np.random.default_rng(SEED)
    fold = np.empty(len(names), int)
    fold[rng.permutation(len(names))] = np.arange(len(names)) % K
    configs = [(t, al) for t in TAUS for al in ALPHAS]
    per = {c: {} for c in configs}
    kept_counts = {c: [] for c in configs}
    t0 = time.perf_counter()
    for k in range(K):
        tr = fold != k
        st_h, st_f = stats(r_head[tr]), stats(r_fit[tr])
        for c in configs:
            off, keep = offsets(st_f, st_h, *c)
            kept_counts[c].append(int(keep.sum()))
            for i in np.where(~tr)[0]:
                n = names[i]
                dets, G, Rh = data[n]
                f2 = fit_mod.fit_detections(flame, dets, lmk_offset=off)
                r = bn.evaluate(flame, f2.vertices, G, Rh, A)
                per[c][n] = {kk: vv for kk, vv in r.items() if kk not in ("aligned", "sRt")}
        print(f"kat {k + 1}/{K} bitti ({time.perf_counter() - t0:.0f} s)", flush=True)
    base_rows = {n: {kk: vv for kk, vv in r.items() if kk not in ("aligned", "sRt")} for n, r in base.items()}
    summ = {"baseline": summarize(base_rows, base_rows)}
    for c in configs:
        s = summarize(per[c], base_rows)
        s["kept_mean"] = float(np.mean(kept_counts[c]))
        s["gate"] = gate(s)
        summ[f"tau={c[0]} alpha={c[1]}"] = s
    (OUT / "cv.json").write_text(json.dumps({"summary": summ, "per_subject": {f"tau={c[0]} alpha={c[1]}": per[c] for c in configs},
                                             "baseline": base_rows, "folds": dict(zip(names, fold.tolist()))},
                                            indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n| ayar | tutulan lmk | burun mm | Δburun | yüz mm | Δyüz | en kötü | >0.3 kötü | >0.3 iyi | |kanat| | |uzunluk| | |çıkıklık| | kapı |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, s in summ.items():
        print(f"| {name} | {s.get('kept_mean', 0):.0f} | {s['nose']:.2f} | {s['d_nose']:+.2f} | {s['face']:.2f} | {s['d_face']:+.2f} | "
              f"{s['worst']:+.2f} | {s['n_worse']}/{s['n']} | {s['n_better']}/{s['n']} | {s['alar_width']:.2f} | {s['length']:.2f} | "
              f"{s['tip_projection']:.2f} | {'GEÇTİ' if s.get('gate') else ('—' if name == 'baseline' else 'KALDI')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
