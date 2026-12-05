"""p05: fotoğraf vs fotoğraf+video. Fit (px/ölçü/gri render) + /reconstruct (doku: video dokuda 0.5 / 0)."""
import json, shutil, sys, time
from pathlib import Path
import cv2, numpy as np
BACK = Path("C:/nose3d/backend"); sys.path[:0] = [str(BACK), str(BACK / "tools")]
from fastapi.testclient import TestClient
import app.main as main
import app.nose_refine as nr
from app.fit import fit_detections
from app.video_frames import extract_views
from benchmark_nose import load_anchors, nose_measures
from render_synthetic import render
from robustness import _server_image, render_glb
OUT = Path("C:/nose3d/debug/video"); OUT.mkdir(parents=True, exist_ok=True)
D = Path("C:/nose3d/data/dev/p05")
FILES = {v: D / f"{v}.jpg" for v in ("front", "right45", "left45", "left90", "right90")}  # p05: standart adlar
VIDEO = next((p for p in (D / "video.mp4", D / "video.mp4.mp4") if p.exists()), D / "video.mp4")
A = load_anchors()
res = {}
with TestClient(main.app) as cl:
    flame, lm = main.app.state.models["flame"], main.app.state.models["landmarks"]
    # --- fit düzeyi
    imgs = {v: _server_image(p) for v, p in FILES.items()}
    dets = {v: d for v, im in imgs.items() if (d := lm.detect(im)) is not None}
    t0 = time.perf_counter(); vv = extract_views(VIDEO, lm, photo_yaws=[d.yaw for d in dets.values()]); tv = time.perf_counter() - t0
    res["video_report"] = vv.report
    fits = {}
    for name, dd in (("photos", dets), ("photos+video", {**dets, **vv.dets})):
        t0 = time.perf_counter(); fit = fit_detections(flame, dd); ms = (time.perf_counter() - t0) * 1000
        V = nr.refine_nose(flame, fit, imgs, flame.masks["nose"], dets=dets)
        k = nr.metric_mm_to_fit(fit, dets)
        m = nose_measures(np.asarray(V) * 1000, np.eye(3), A)
        fits[name] = (fit, V)
        res[name] = {"px": {v: round(e, 2) for v, e in fit.px_error.items()},
                     "mm": {q: round(m[q] / k, 1) for q in ("length", "alar_width", "tip_projection")},
                     "fit_ms": round(ms), "focal": {v: round(c.focal) for v, c in fit.cameras.items()}}
    # gri geometri: fotoğraf kameralarında (her fit kendi kamerası), foto | yalnız foto | foto+video
    F = np.asarray(flame.faces); GRAY = np.tile(np.array([200.0, 190.0, 180.0]), (5023, 1)); S = 360
    def cut(img, cam, V, k=1.3, mask="face"):
        p = cam.project(V[flame.masks[mask]]); c = (p.min(0) + p.max(0)) / 2; r = k * np.ptp(p, 0).max() / 2
        H, W = img.shape[:2]; pad = cv2.copyMakeBorder(img, H, H, W, W, cv2.BORDER_CONSTANT, value=(230, 230, 230))
        x0, y0, x1, y1 = int(c[0] - r) + W, int(c[1] - r) + H, int(c[0] + r) + W, int(c[1] + r) + H
        return cv2.resize(pad[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_AREA)
    rows = []
    for v in ("front", "right45", "left45", "left90"):
        ref_cam = fits["photos"][0].cameras[v]; Vr = fits["photos"][1]
        tiles = [cut(imgs[v], ref_cam, Vr)] + [cut(render(fits[n][1], F, GRAY, fits[n][0].cameras[v]), ref_cam, Vr) for n in ("photos", "photos+video")]
        r = np.concatenate(tiles, 1); cv2.putText(r, v, (8, S - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2); rows.append(r)
    cf = fits["photos"][0].cameras["front"]
    tiles = [cut(imgs["front"], cf, fits["photos"][1], 1.6, "nose")] + [cut(render(fits[n][1], F, GRAY, fits[n][0].cameras["front"]), cf, fits["photos"][1], 1.6, "nose") for n in ("photos", "photos+video")]
    rows.append(np.concatenate(tiles, 1))
    sh = cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR)
    for i, t in enumerate(["foto", "yalniz foto", "foto + video"]):
        cv2.putText(sh, t, (8 + i * S, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / "p05_geometry.jpg"), sh, [cv2.IMWRITE_JPEG_QUALITY, 90])
    # seçilen video kareleri
    if vv.images:
        th = [cv2.resize(im, (round(im.shape[1] * 400 / im.shape[0]), 400)) for im in vv.images.values()]
        strip = np.concatenate(th, 1)
        for i, (n, r) in enumerate(vv.report["views"].items()):
            cv2.putText(strip, f"{r['yaw']:+.0f}", (8 + sum(t.shape[1] for t in th[:i]), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        cv2.imwrite(str(OUT / "p05_video_frames.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    # --- /reconstruct düzeyi (doku)
    def post(with_video, tex_w):
        main.VIDEO_TEXTURE_WEIGHT = tex_w
        fl = {v: (p.name, p.read_bytes(), "image/jpeg") for v, p in FILES.items()}
        if with_video:
            fl["video"] = ("video.mp4", VIDEO.read_bytes(), "video/mp4")
        t0 = time.perf_counter(); r = cl.post("/reconstruct", files=fl).json(); wall = (time.perf_counter() - t0) * 1000
        glb = BACK / "outputs" / r["model_id"] / "head.glb"
        return r, wall, glb
    glbs = {}
    for name, wv, tw in (("photos", False, 0.5), ("video fit+doku", True, 0.5), ("video yalniz fit", True, 0.0)):
        r, wall, glb = post(wv, tw)
        res.setdefault("reconstruct", {})[name] = {"wall_ms": round(wall), "steps_ms": r["steps_ms"], "warnings": [w for w in r["warnings"] if "STUB" not in w]}
        glbs[name] = glb
    main.VIDEO_TEXTURE_WEIGHT = 0.5
    rows = []
    for yaw, v in ((0, "front"), (45, "right45"), (-45, "left45"), (90, "right90"), (-90, "left90")):
        ph = imgs.get(v)
        t0 = cv2.resize(cv2.cvtColor(ph, cv2.COLOR_RGB2BGR), (480, 640)) if ph is not None else np.full((640, 480, 3), 235, np.uint8)
        rows.append(np.concatenate([t0] + [render_glb(glbs[n], yaw) for n in glbs], 1))
    sh = np.concatenate(rows, 0)
    for i, t in enumerate(["foto", *glbs]):
        cv2.putText(sh, t, (8 + i * 480, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / "p05_textured.jpg"), sh, [cv2.IMWRITE_JPEG_QUALITY, 88])
(OUT / "ab_video.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str))
