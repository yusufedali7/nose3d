"""Video bonusu: videodan fotoğrafların kapsamadığı açılarda ek görünümler (fit + doku için).

Sahibi: A

extract_views(video_path, landmarker, photo_yaws) → VideoViews
  1. OpenCV ile ~0.15 s'de bir kare (grab ile atlanır, yalnızca seçilen kareler çözülür); döndürme
     meta verisi uygulanır; uzun kenar ≤ 1024 px (fotoğraflarla aynı).
  2. Bulanık kareler atılır: küçültülmüş gri karede Laplasyen varyansı < BLUR_REL × medyan.
  3. MediaPipe en fazla MAX_DETECT kareye (zamanda eşit aralıklı) uygulanır → yaw; yüzsüz kareler atılır.
  4. Yaw kutuları (±15, ±30, ±50–65): fotoğrafın zaten düştüğü kutu atlanır; her kutuda yüz bölgesi en
     keskin kare seçilir (en fazla 6 kare).
Hiçbir hata isteği düşürmez: kullanılamayan video → boş sonuç + `reason`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

STEP_S = 0.15  # kare aralığı (s)
MAX_SIDE_PX = 1024
MAX_DETECT = 40  # MediaPipe'a girecek en fazla kare (süre bütçesi)
BLUR_REL = 0.5  # medyan keskinliğin bu katından bulanık kareler atılır
SHARP_SIDE_PX = 320  # bulanıklık ölçümü için küçültme
# (alt, üst) |yaw| aralıkları; işaretle iki yana açılır → en fazla 6 kutu
YAW_BINS = ((8.0, 22.0), (22.0, 40.0), (50.0, 65.0))
MAX_VIEWS = 6
PREFIX = "video_"


@dataclass
class VideoViews:
    images: dict[str, np.ndarray] = field(default_factory=dict)  # "video_<i>" → RGB
    dets: dict = field(default_factory=dict)  # "video_<i>" → landmarks.Detection
    report: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return bool(self.dets)


def is_video_view(view: str) -> bool:
    return view.startswith(PREFIX)


def _open(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def _manual_rotation(cap: cv2.VideoCapture) -> int | None:
    """OpenCV döndürmeyi kendisi uygulamıyorsa meta veriden cv2.ROTATE_* kodu (yoksa None)."""
    if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) == 1:
        return None
    deg = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360
    return {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(deg)


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _small_gray(rgb: np.ndarray, side: int = SHARP_SIDE_PX) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else g


def read_frames(video_path: Path, step_s: float = STEP_S) -> tuple[list[tuple[float, np.ndarray]], dict]:
    """(zaman s, RGB kare) listesi; döndürme uygulanmış, uzun kenar ≤ MAX_SIDE_PX."""
    info: dict = {}
    cap = _open(video_path)
    if not cap.isOpened():
        return [], {"reason": "video açılamadı"}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 480 else 30.0
        every = max(1, round(fps * step_s))
        rot = _manual_rotation(cap)
        info.update(fps=round(fps, 2), every=every, rotation=None if rot is None else int(rot))
        frames, i = [], 0
        while cap.grab():
            if i % every == 0:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    if rot is not None:
                        bgr = cv2.rotate(bgr, rot)
                    h, w = bgr.shape[:2]
                    s = MAX_SIDE_PX / max(h, w)
                    if s < 1:
                        bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                    frames.append((i / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            i += 1
        info.update(n_frames=i, duration_s=round(i / fps, 2), n_sampled=len(frames))
        if frames:
            info["size"] = list(frames[0][1].shape[:2])
        return frames, info
    finally:
        cap.release()


def _bins() -> list[tuple[float, float]]:
    out = []
    for lo, hi in YAW_BINS:
        out += [(lo, hi), (-hi, -lo)]
    return out


def _face_sharpness(rgb: np.ndarray, pts: np.ndarray) -> float:
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    H, W = rgb.shape[:2]
    crop = rgb[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
    if crop.size == 0:
        return 0.0
    return _sharpness(_small_gray(crop, 256))


def extract_views(video_path: Path | str, landmarker, photo_yaws: list[float] | tuple = (),
                  max_views: int = MAX_VIEWS, timings: dict | None = None) -> VideoViews:
    """Videodan ek görünümler. landmarker: `landmarks.Landmarks` (detect(rgb) → Detection | None)."""
    out = VideoViews()
    rep = out.report
    t0 = time.perf_counter()
    try:
        frames, info = read_frames(Path(video_path))
    except Exception as e:  # noqa: BLE001 — bozuk kap/codec: yalnızca rapor
        frames, info = [], {"reason": f"video okunamadı: {e}"}
    rep.update(info)
    t_read = time.perf_counter()
    if not frames:
        rep.setdefault("reason", "videodan kare okunamadı")
        _finish(out, timings, t0, t_read, t_read)
        return out

    sharp = np.array([_sharpness(_small_gray(f)) for _, f in frames])
    keep = np.flatnonzero(sharp >= BLUR_REL * np.median(sharp))
    if len(keep) > MAX_DETECT:
        keep = keep[np.round(np.linspace(0, len(keep) - 1, MAX_DETECT)).astype(int)]
    rep["n_sharp"] = int((sharp >= BLUR_REL * np.median(sharp)).sum())

    cands = []  # (yaw, yüz keskinliği, zaman, kare, det)
    for i in keep:
        t, rgb = frames[i]
        det = landmarker.detect(rgb)
        if det is None:
            continue
        cands.append((float(det.yaw), _face_sharpness(rgb, det.points478), t, rgb, det))
    t_det = time.perf_counter()
    rep["n_detected"] = len(cands)
    rep["yaw_range"] = [round(min(c[0] for c in cands), 1), round(max(c[0] for c in cands), 1)] if cands else None

    chosen = []
    covered = []
    for lo, hi in _bins():
        if any(lo <= y <= hi for y in photo_yaws):
            covered.append([lo, hi])
            continue
        inbin = [c for c in cands if lo <= c[0] <= hi]
        if inbin:
            chosen.append(max(inbin, key=lambda c: c[1]))
    chosen = sorted(chosen, key=lambda c: c[0])[:max_views]
    rep["bins_covered_by_photos"] = covered
    for k, (yaw, sh, t, rgb, det) in enumerate(chosen):
        name = f"{PREFIX}{k}"
        out.images[name], out.dets[name] = rgb, det
    rep["views"] = {f"{PREFIX}{k}": {"t_s": round(c[2], 2), "yaw": round(c[0], 1), "sharpness": round(c[1], 1)}
                    for k, c in enumerate(chosen)}
    if not chosen:
        rep["reason"] = "videoda fotoğrafların kapsamadığı açıda net yüz bulunamadı" if cands else "videoda yüz bulunamadı"
    _finish(out, timings, t0, t_read, t_det)
    return out


def _finish(out: VideoViews, timings: dict | None, t0: float, t_read: float, t_det: float) -> None:
    now = time.perf_counter()
    ms = {"read": round((t_read - t0) * 1000), "detect": round((t_det - t_read) * 1000), "total": round((now - t0) * 1000)}
    out.report["ms"] = ms
    if timings is not None:
        timings.update(ms)
    log.info("video: %s", {k: v for k, v in out.report.items()})
