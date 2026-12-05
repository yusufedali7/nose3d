"""Fit hiperparametreleri: Ava256 16 denekte ızgara → denek başına burun/kanat hatası (ham fit, refine yok).
Sonuç: debug/experiments/tune_results.json  {config_key: {subject: {nose, alar, face, ms}}}. CV seçimi cv.py'de."""
import json
import sys
import time
from pathlib import Path

import numpy as np

BACK = Path("C:/nose3d/backend")
sys.path[:0] = [str(BACK), str(BACK / "tools")]
import app.fit as fm  # noqa: E402
from benchmark_nose import ROOT, evaluate, head_frame, load_anchors  # noqa: E402
from robustness import _server_image  # noqa: E402

OUT = Path("C:/nose3d/debug/experiments/tune_results.json")
OUT.parent.mkdir(parents=True, exist_ok=True)
flame, lm = fm._models(BACK / "assets")
A = load_anchors()
subjects = sorted(p for p in ROOT.iterdir() if (p / "gt.json").exists())
data = {}
for p in subjects:
    gt = json.loads((p / "gt.json").read_text())
    G = np.asarray(gt["vertices_world_mm"])
    Rh, _ = head_frame(flame, G)
    imgs = {v: _server_image(p / f"{v}.jpg") for v in ("front", "right45", "left45")}
    dets = {v: d for v, im in imgs.items() if (d := lm.detect(im)) is not None}
    data[p.name] = (dets, G, Rh)


def make_stages(ncomp):
    def stages(prob, pose, hist, steps_ms):
        t0 = time.perf_counter()
        prob.shape_mask[:, :min(100, ncomp)] = 1
        l1 = prob.run(pose + [{"params": [prob.log_f], "lr": 0.005}, {"params": [prob.shape], "lr": 0.05}], fm.STEPS_SHAPE100, hist)
        if ncomp > 100:
            saved = {k: v.detach().clone() for k, v in prob.state_dict().items()}
            prob.shape_mask[:, :ncomp] = 1
            slow = [dict(g, lr=g["lr"] * 0.25) for g in pose]
            l2 = prob.run(slow + [{"params": [prob.shape], "lr": 0.02}], fm.STEPS_SHAPE300, hist)
            if not l2 <= l1:
                prob.load_state_dict(saved)
                prob.shape_mask[:, 100:] = 0
        steps_ms["shape"] = round((time.perf_counter() - t0) * 1000)
    return stages


def run(prior, ncomp, wn, we):
    key = f"prior={prior:g},comp={ncomp},nose={wn:g},eyemouth={we:g}"
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if key in res:
        return key, res[key]
    fm.SHAPE_PRIOR, fm.W_NOSE, fm.W_EYE_MOUTH = prior, wn, we
    fm._shape_stages = make_stages(ncomp)
    rows = {}
    for name, (dets, G, Rh) in data.items():
        t0 = time.perf_counter()
        fit = fm.fit_detections(flame, dets)
        ms = (time.perf_counter() - t0) * 1000
        r = evaluate(flame, fit.vertices, G, Rh, A)
        rows[name] = {"nose": r["nose_mean"], "alar": r["measures"]["alar_width"], "face": r["face_mean"], "ms": ms,
                      "length": r["measures"]["length"], "tip": r["measures"]["tip_projection"]}
    res[key] = rows
    OUT.write_text(json.dumps(res, indent=1))
    nm = np.mean([r["nose"] for r in rows.values()])
    print(f"{key}: burun {nm:.3f} kanat |{np.mean([abs(r['alar']) for r in rows.values()]):.2f}| "
          f"yüz {np.mean([r['face'] for r in rows.values()]):.3f} ms {np.mean([r['ms'] for r in rows.values()]):.0f}", flush=True)
    return key, rows


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "A":
        for prior in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
            for comp in (100, 200, 300):
                run(prior, comp, 3.0, 2.0)
    elif stage == "B":
        prior, comp = float(sys.argv[2]), int(sys.argv[3])
        for wn in (1.0, 3.0, 5.0):
            for we in (1.0, 2.0, 3.0):
                run(prior, comp, wn, we)
