"""10 s 1080p (dikey, döndürme yok) sentetik video: p05 video karelerini 1080×1920'ye büyütüp kaydırarak yazar; süreyi ölçer."""
import sys, time
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = ["C:/nose3d/backend"]
from app.fit import _models
from app.video_frames import extract_views
flame, lm = _models(Path("C:/nose3d/backend/assets")); lm.detect(np.zeros((64, 64, 3), np.uint8))
src = cv2.VideoCapture(str(next(p for p in (Path("C:/nose3d/data/dev/p05/video.mp4"), Path("C:/nose3d/data/dev/p05/video.mp4.mp4")) if p.exists()))); fr = []
while True:
    ok, f = src.read()
    if not ok: break
    fr.append(f)
out = Path(sys.argv[1]); w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1080, 1920))
for i in range(300):
    f = cv2.resize(fr[int(i / 300 * (len(fr) - 1))], (1080, 1920), interpolation=cv2.INTER_CUBIC); w.write(f)
w.release()
for _ in range(3):
    t0 = time.perf_counter(); vv = extract_views(out, lm, photo_yaws=[-2, 40, -36, -66])
    print(f"{(time.perf_counter() - t0) * 1000:.0f} ms", vv.report["ms"], vv.report["n_sampled"], vv.report["size"], {k: v["yaw"] for k, v in vv.report["views"].items()})
