"""Burun de-shrinkage (nose_refine.deshrink_nose) için Ava256 değerlendirmesi ve 5 katlı CV.

Sahibi: A. Her denek bir kez fit edilir (landmark düzeltmesi kapalı), sonra her (k, kx) için:
deshrink → alar_flare (+NOSE3D_ALAR_FLARE_MM) → benchmark_nose.evaluate. Ölçüler: burun hatası, uzunluk / kanat /
uç çıkıklığı / kemer hataları ve deneklerarası yayılım (model std / GT std).
CV: 5 kat; eğitim katlarında "kötüleşen (> 0.3 mm) oranı ≤ 3/16" koşulunu sağlayan en düşük burun hatalı ayar seçilir,
test katında ölçülür. Kullanım (backend/ içinden):
    ../venv/Scripts/python tools/experiments/deshrink/deshrink_cv.py
Çıktı: debug/deshrink/ (report.md, report.json)
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(BACKEND), str(BACKEND / "tools")]
os.environ["NOSE3D_LMK_CORRECTION"] = ""

import benchmark_nose as bn  # noqa: E402

OUT = BACKEND.parent / "debug" / "deshrink"
KS = [1.0, 1.3, 1.6, 2.0]
Q = ("length", "alar_width", "tip_projection", "hump")
WORSE_MM, WORSE_FRAC = 0.3, 3 / 16
K_FOLDS, SEED = 5, 0


def main() -> int:
    from app.fit import _models
    from app.nose_refine import NoseBand, apply_alar_width_prior, deshrink_nose, metric_mm_to_fit

    flame, lm = _models(BACKEND / "assets")
    A = bn.load_anchors()
    subjects = sorted(p for p in bn.ROOT.iterdir() if (p / "gt.json").exists())
    names = [p.name for p in subjects]
    configs = list(itertools.product(KS, KS))  # (k, kx)
    res = {c: {} for c in configs}
    gt_meas = {}
    for p in subjects:
        G = np.asarray(json.loads((p / "gt.json").read_text())["vertices_world_mm"])
        Rh, _ = bn.head_frame(flame, G)
        fit, dets, _, _ = bn.fit_subject(flame, lm, p)
        V0 = fit.vertices
        band = NoseBand(flame, V0, flame.masks["nose"])
        mm = metric_mm_to_fit(fit, dets)
        gt_meas[p.name] = bn.nose_measures(G, Rh, A)
        for c in configs:
            rep: dict = {}
            V = deshrink_nose(flame, V0, c[0], c[1], band=band, report=rep)
            V = apply_alar_width_prior(flame, V, mm)
            r = bn.evaluate(flame, V, G, Rh, A)
            res[c][p.name] = {"nose": r["nose_mean"], "face": r["face_mean"], "err": r["measures"],
                              "model": bn.nose_measures(r["aligned"], Rh, A), "capped": rep.get("deshrink_capped", 0),
                              "max_mm": rep.get("deshrink_max_mm", 0.0)}
        print(p.name, " ".join(f"k{c[0]}/{c[1]} {res[c][p.name]['nose']:.2f}" for c in [(1.0, 1.0), (1.6, 1.6), (2.0, 2.0)]),
              flush=True)

    base = res[(1.0, 1.0)]
    gt = np.array([[gt_meas[n][q] for q in Q] for n in names])

    def summ(c, idx=None):
        ns = names if idx is None else [names[i] for i in idx]
        r = res[c]
        d = np.array([r[n]["nose"] - base[n]["nose"] for n in ns])
        model = np.array([[r[n]["model"][q] for q in Q] for n in ns])
        g = np.array([[gt_meas[n][q] for q in Q] for n in ns])
        return {"nose": float(np.mean([r[n]["nose"] for n in ns])), "d_nose": float(d.mean()), "worst": float(d.max()),
                "n_worse": int((d > WORSE_MM).sum()), "n_better": int((d < -WORSE_MM).sum()), "n": len(ns),
                "face": float(np.mean([r[n]["face"] for n in ns])),
                **{f"abs_{q}": float(np.mean([abs(r[n]["err"][q]) for n in ns])) for q in Q},
                **{f"mean_{q}": float(np.mean([r[n]["err"][q] for n in ns])) for q in Q},
                **{f"std_ratio_{q}": float(model[:, j].std() / g[:, j].std()) for j, q in enumerate(Q)},
                "capped": int(sum(r[n]["capped"] for n in ns)), "max_mm": float(max(r[n]["max_mm"] for n in ns))}

    full = {c: summ(c) for c in configs}
    # 5 katlı CV (iç içe seçim)
    rng = np.random.default_rng(SEED)
    fold = np.empty(len(names), int)
    fold[rng.permutation(len(names))] = np.arange(len(names)) % K_FOLDS
    chosen, cv_rows = [], {}
    for f in range(K_FOLDS):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        ok = [c for c in configs if summ(c, tr)["n_worse"] <= WORSE_FRAC * len(tr)]
        best = min(ok, key=lambda c: summ(c, tr)["nose"])
        chosen.append(best)
        for i in te:
            cv_rows[names[i]] = (best, res[best][names[i]]["nose"] - base[names[i]]["nose"], res[best][names[i]])
    d = np.array([v[1] for v in cv_rows.values()])
    cv = {"chosen_per_fold": [list(c) for c in chosen], "nose": float(np.mean([v[2]["nose"] for v in cv_rows.values()])),
          "base_nose": float(np.mean([base[n]["nose"] for n in names])), "d_nose": float(d.mean()), "worst": float(d.max()),
          "n_worse": int((d > WORSE_MM).sum()), "n_better": int((d < -WORSE_MM).sum()), "n": len(d),
          **{f"abs_{q}": float(np.mean([abs(v[2]["err"][q]) for v in cv_rows.values()])) for q in Q}}

    OUT.mkdir(parents=True, exist_ok=True)
    L = [f"Ava256 {len(names)} denek. GT yayılımı (std mm): " + ", ".join(f"{q} {gt[:, j].std():.1f}" for j, q in enumerate(Q)), "",
         "| k | kx | burun mm | Δburun | en kötü | >0.3 kötü | >0.3 iyi | yüz | |uzunluk| | |kanat| | |çıkıklık| | |kemer| | "
         "ort kanat hatası | ort çıkıklık hatası | std oranı uzunluk/kanat/çıkıklık/kemer | sınırda vtx | maks ek mm |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in configs:
        s = full[c]
        L.append(f"| {c[0]} | {c[1]} | {s['nose']:.2f} | {s['d_nose']:+.2f} | {s['worst']:+.2f} | {s['n_worse']}/{s['n']} | "
                 f"{s['n_better']}/{s['n']} | {s['face']:.2f} | {s['abs_length']:.2f} | {s['abs_alar_width']:.2f} | "
                 f"{s['abs_tip_projection']:.2f} | {s['abs_hump']:.2f} | {s['mean_alar_width']:+.2f} | {s['mean_tip_projection']:+.2f} | "
                 + "/".join(f"{s[f'std_ratio_{q}']:.2f}" for q in Q) + f" | {s['capped']} | {s['max_mm']:.1f} |")
    L += ["", f"CV (5 kat, iç içe seçim): seçilen (k, kx) katlara göre {cv['chosen_per_fold']}",
          f"burun {cv['base_nose']:.2f} → {cv['nose']:.2f} mm (Δ {cv['d_nose']:+.2f}), en kötü {cv['worst']:+.2f}, "
          f"> 0.3 mm kötü {cv['n_worse']}/{cv['n']} (kapı ≤ {WORSE_FRAC * cv['n']:.1f}), > 0.3 mm iyi {cv['n_better']}/{cv['n']}; "
          + ", ".join(f"|{q}| {cv[f'abs_{q}']:.2f}" for q in Q)]
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps({"full": {f"{c[0]},{c[1]}": full[c] for c in configs}, "cv": cv,
                                                 "per_subject": {f"{c[0]},{c[1]}": res[c] for c in configs},
                                                 "folds": dict(zip(names, fold.tolist()))}, indent=1), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
