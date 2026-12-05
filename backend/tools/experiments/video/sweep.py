import sys
from pathlib import Path
import numpy as np
BACK = Path("C:/nose3d/backend"); sys.path[:0] = [str(BACK), str(BACK / "tools")]
import app.fit as fm
from app.video_frames import extract_views
from robustness import _server_image
flame, lm = fm._models(BACK / "assets")
D = Path("C:/nose3d/data/dev/p05")
FILES = {v: D / f"{v}.jpg" for v in ("front", "right45", "left45", "left90")}  # p05: standart adlar
VIDEO = next((p for p in (D / "video.mp4", D / "video.mp4.mp4") if p.exists()), D / "video.mp4")
imgs = {v: _server_image(p) for v, p in FILES.items()}
dets = {v: lm.detect(im) for v, im in imgs.items()}
vv = extract_views(VIDEO, lm, photo_yaws=[d.yaw for d in dets.values()])
P = list(FILES)
base = None
for name, w, dd in [("photos#1", 0.5, dets), ("photos#2", 0.5, dets)] + [(f"video w={w}", w, {**dets, **vv.dets}) for w in (0.1, 0.25, 0.5, 1.0)]:
    fm.VIDEO_VIEW_WEIGHT = w
    f = fm.fit_detections(flame, dd)
    if base is None: base = f
    print(f"{name:12s}", " ".join(f"{v}:{f.px_error[v]:.2f}" for v in P), f"| mean {np.mean([f.px_error[v] for v in P]):.3f}",
          f"| ΔV max {np.abs(f.vertices - base.vertices).max()*1000:.2f} mm")
