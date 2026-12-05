"""Denek başına: legacy(+2) vs ava256(+1) pipeline; büzülme korelasyonu (hata ~ GT − FLAME ortalaması)."""
import json, sys
from pathlib import Path
import numpy as np
BACK = Path("C:/nose3d/backend"); sys.path[:0] = [str(BACK), str(BACK / "tools")]
from benchmark_nose import ROOT, head_frame, load_anchors, nose_measures
from app.flame_model import load_flame
S = Path(sys.argv[1])
fl = load_flame(BACK / "assets", device="cpu", warmup=False)
A = load_anchors()
T = fl.v_template.numpy().astype(float) * 1000
mean = nose_measures(T, np.eye(3), A)
L = json.load(open(S / "report_legacy.json")); N = json.load(open(S / "report_new.json"))
subs = sorted(N["pipeline"])
dev = {}
for s in subs:
    G = np.asarray(json.loads((ROOT / s / "gt.json").read_text())["vertices_world_mm"])
    Rh, _ = head_frame(fl, G)
    m = nose_measures(G, Rh, A); dev[s] = {q: m[q] - mean[q] for q in m}
print("FLAME ortalaması:", {k: round(v, 1) for k, v in mean.items()})
print("\n(a) büzülme: hata = a + b·(GT − FLAME ort.)  [ham fit, alar_flare yok]")
print("ölçü | ayar | r | eğim b | kesişim a")
for q in ("alar_width", "length", "tip_projection"):
    x = np.array([dev[s][q] for s in subs])
    for nm, R in (("legacy", L), ("ava256", N)):
        y = np.array([R["baseline"][s]["measures"][q] for s in subs])
        b, a = np.polyfit(x, y, 1)
        print(f"{q} | {nm} | {np.corrcoef(x, y)[0, 1]:+.2f} | {b:+.2f} | {a:+.2f}")
print("\ndenek | GT kanat − ort. | burun legacy+2 → ava256+1 | fark | kanat legacy+2 → ava256+1 | uzunluk legacy → ava256 | çıkıklık legacy → ava256")
for s in subs:
    l, n = L["pipeline"][s], N["pipeline"][s]
    print(f"{s[-6:]} | {dev[s]['alar_width']:+.1f} | {l['nose_mean']:.2f} → {n['nose_mean']:.2f} | {n['nose_mean'] - l['nose_mean']:+.2f} | "
          f"{l['measures']['alar_width']:+.1f} → {n['measures']['alar_width']:+.1f} | {l['measures']['length']:+.1f} → {n['measures']['length']:+.1f} | "
          f"{l['measures']['tip_projection']:+.1f} → {n['measures']['tip_projection']:+.1f}")
f = lambda R, k, q=None: np.mean([abs(R["pipeline"][s]["measures"][q]) if q else R["pipeline"][s][k] for s in subs])
print(f"ort. | | {f(L,'nose_mean'):.2f} → {f(N,'nose_mean'):.2f} | | |{f(L,0,'alar_width'):.2f}| → |{f(N,0,'alar_width'):.2f}| | |{f(L,0,'length'):.2f}| → |{f(N,0,'length'):.2f}| | |{f(L,0,'tip_projection'):.2f}| → |{f(N,0,'tip_projection'):.2f}|")
d = [N["pipeline"][s]["nose_mean"] - L["pipeline"][s]["nose_mean"] for s in subs]
print(f"> 0.3 mm kötüleşen: {sum(x > 0.3 for x in d)}/16; yüz {np.mean([L['pipeline'][s]['face_mean'] for s in subs]):.2f} → {np.mean([N['pipeline'][s]['face_mean'] for s in subs]):.2f}")
print(f"kanat |hata| kötüleşen: {sum(abs(N['pipeline'][s]['measures']['alar_width']) > abs(L['pipeline'][s]['measures']['alar_width']) + 0.3 for s in subs)}/16 (>0.3 mm)")
