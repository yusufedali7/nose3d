import json, sys, numpy as np, torch
from pathlib import Path
sys.path.insert(0, "tools"); sys.path.insert(0, ".")
from app.fit import _models, FitResult
from app.landmarks import load_image
from app.nose_refine import refine_nose, Segmenter
from scipy.spatial.transform import Rotation
fl, lm = _models(Path("assets")); seg = Segmenter(Path("assets")); nose = fl.masks["nose"]
F=np.diag([1,-1,-1]); eul=lambda R: Rotation.from_matrix(F@np.array(R)).as_euler("YXZ",degrees=True).round(1)
rows=[]
for s in ["n01","n02","n03"]:
    d = Path(f"../data/synth/{s}"); tr = json.loads((d/"truth.json").read_text()); T = np.array(tr["vertices"])
    with torch.no_grad():
        V = fl(shape=torch.as_tensor(tr["beta"], dtype=torch.float32, device=fl.device)[None]); V = (V - fl.eye_midpoint(V)[:, None])[0].cpu().numpy().astype(float)
    imgs = {v: load_image(d/f"{v}.png") for v in ["right90","left90"]}
    rep={}
    Vr = refine_nose(fl, FitResult(vertices=V, shape=None, cameras={}), imgs, nose, segmenter=seg, report=rep, debug_dir=Path(f"../debug/{s}_oracle90"))
    e = lambda X: 1000*np.linalg.norm(X[nose]-T[nose],axis=1).mean()
    rows.append((e(V), e(Vr)))
    print(f"{s}: oracle {e(V):.2f} -> {e(Vr):.2f} mm; px", {k:(round(v['profile_px_before'],1), round(v['profile_px_after'],1)) for k,v in rep['views'].items()},
          "yaw true/fit", {v: (eul(tr["cameras"][v]["R"])[0], eul(rep["views"][v]["camera"]["R"])[0]) for v in rep["views"]}, f"maxδ {rep['max_offset_mm']:.1f}")
print("avg", np.mean(rows,0).round(2))
