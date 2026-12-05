import sys, time
from pathlib import Path
import cv2
sys.path[:0] = ["C:/nose3d/backend", "C:/nose3d/backend/tools"]
from app.fit import _models
from robustness import _server_image
flame, lm = _models(Path("C:/nose3d/backend/assets"))
d = Path("C:/nose3d/data/dev/p05")
for f in sorted(d.iterdir()):
    if f.suffix.lower() in (".jpeg", ".jpg", ".png"):
        im = _server_image(f); det = lm.detect(im)
        print(f.name, im.shape, None if det is None else f"yaw {det.yaw:+.0f} pitch {det.pitch:+.0f}")
v = next(p for p in (d / "video.mp4", d / "video.mp4.mp4") if p.exists())
cap = cv2.VideoCapture(str(v))
print("cv", cv2.__version__, "fps", cap.get(cv2.CAP_PROP_FPS), "n", cap.get(cv2.CAP_PROP_FRAME_COUNT),
      "wh", cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
      "rot", cap.get(cv2.CAP_PROP_ORIENTATION_META), "autorot", cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
ok, fr = cap.read(); print("frame", fr.shape)
t0 = time.perf_counter(); n = 0
while cap.grab(): n += 1
print("grab all", n, round((time.perf_counter() - t0) * 1000), "ms")
