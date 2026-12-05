"""MediaPipe Face Landmarker ile yüz noktaları (görünüm başına 478 nokta).

Sahibi: A

Model dosyası `face_landmarker.task`, backend/assets/ altında adıyla aranır.
Landmark yalnızca 0° ve ±45° görünümlerde kullanılır; ±90°'de sadece siluet.

Açı kuralı (derece, baş dönüşü, OpenGL kamera çerçevesi: x sağ, y yukarı, z kameraya):
  yaw > 0  → burun görüntünün SAĞINA döner, kişinin SAĞ yanağı görünür (= right45, ≈ +45)
  pitch > 0 → burun aşağı; roll > 0 → baş saat yönünün tersine yatar.
Bu işaretler render edilmiş FLAME kafasıyla doğrulanmıştır (backend/tools/render_synthetic.py).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

NUM_LANDMARKS = 478
MAX_SIDE = 1024  # landmark için küçültme (hız kuralı); çıktı pikselleri ORİJİNAL boyuttadır


@dataclass
class Detection:
    image_size: tuple[int, int]  # (H, W) orijinal görüntü
    points478: np.ndarray  # (478, 2) piksel (x sağ, y aşağı), orijinal boyut
    depth478: np.ndarray  # (478,) MediaPipe göreli derinlik (x ölçeğinde piksel)
    points105: np.ndarray  # (105, 2) embedding sırasıyla (landmark_indices)
    yaw: float
    pitch: float
    roll: float
    ms: int


def load_landmarker(model_path: Path):
    """Face Landmarker'ı uygulama açılışında bir kez yükler (lifespan)."""
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def load_image(path: Path) -> np.ndarray:
    """EXIF dönüşünü uygulayarak HxWx3 RGB uint8 okur (telefon fotoğrafları)."""
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def _euler_from_matrix(M: np.ndarray) -> tuple[float, float, float]:
    from scipy.spatial.transform import Rotation

    U, _, Vt = np.linalg.svd(M[:3, :3])  # ölçek/gürültüye karşı ortogonalleştir
    R = U @ Vt
    yaw, pitch, roll = Rotation.from_matrix(R).as_euler("YXZ", degrees=True)
    # MediaPipe kanonik çerçevesi GL ile aynı yönde: işaretler doğrudan kurala uyar (sentetik render ile doğrulandı).
    return float(yaw), float(pitch), float(roll)


def detect_landmarks(landmarker, image: np.ndarray) -> np.ndarray | None:
    """Görüntüdeki yüz noktalarını bulur (sözleşme: main.py bunu çağırır).

    Args:
        landmarker: `load_landmarker` çıktısı.
        image: HxWx3 RGB uint8.

    Returns:
        (478, 3) piksel koordinatları (x, y) + göreli derinlik (x ölçeğinde px); yüz yoksa None.
    """
    out = _detect_raw(landmarker, image)
    return None if out is None else out[0]


def _detect_raw(landmarker, image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None] | None:
    """((478, 3) noktalar, 4x4 yüz dönüşüm matrisi veya None); yüz yoksa None."""
    import mediapipe as mp

    H, W = image.shape[:2]
    k = min(1.0, MAX_SIDE / max(H, W))
    small = image
    if k < 1.0:
        small = np.asarray(Image.fromarray(image).resize((round(W * k), round(H * k)), Image.BILINEAR))
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    if not res.face_landmarks:
        return None
    lm = np.array([(p.x * W, p.y * H, p.z * W) for p in res.face_landmarks[0]], dtype=np.float64)
    M = np.asarray(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
    return lm, M


class Landmarks:
    """Tek bir FaceLandmarker + FLAME embedding indeksleri; sunucu açılışında bir kez kurulur."""

    def __init__(self, asset_dir: Path, landmark_indices: np.ndarray | None = None) -> None:
        from app.flame_model import find_asset

        self.landmarker = load_landmarker(find_asset(asset_dir, "face_landmarker.task"))
        if landmark_indices is None:
            landmark_indices = np.load(find_asset(asset_dir, "mediapipe_landmark_embedding.npz"))["landmark_indices"]
        self.landmark_indices = np.asarray(landmark_indices, dtype=np.int64)

    def detect(self, image_or_path) -> Detection | None:
        t0 = time.perf_counter()
        image = load_image(Path(image_or_path)) if isinstance(image_or_path, (str, Path)) else image_or_path
        out = _detect_raw(self.landmarker, image)
        if out is None:
            return None
        lm, M = out
        yaw, pitch, roll = _euler_from_matrix(M) if M is not None else (0.0, 0.0, 0.0)
        ms = round((time.perf_counter() - t0) * 1000)
        log.info("landmarks: %d ms, yaw %.1f pitch %.1f roll %.1f", ms, yaw, pitch, roll)
        return Detection(
            image_size=image.shape[:2],
            points478=lm[:, :2],
            depth478=lm[:, 2],
            points105=lm[self.landmark_indices, :2],
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            ms=ms,
        )


def save_debug_overlay(image: np.ndarray, landmarks: np.ndarray, out_path: Path, color=(0, 255, 0)) -> None:
    """Landmark'ları fotoğrafın üstüne çizip debug PNG kaydeder."""
    import cv2

    img = np.ascontiguousarray(image[..., ::-1])
    r = max(2, round(max(img.shape[:2]) / 400))
    for x, y in landmarks[:, :2]:
        cv2.circle(img, (round(x), round(y)), r, color[::-1], -1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def save_fit_overlay(image: np.ndarray, detected: np.ndarray, projected: np.ndarray, vertices: np.ndarray,
                     faces: np.ndarray, camera, out_path: Path, used: np.ndarray | None = None) -> None:
    """Fit debug PNG: ince tel kafes (kameraya bakan üçgenler) + tespit (yeşil) + FLAME izdüşümü (kırmızı).

    Fit'te kullanılmayan (uzak yan) tespit noktaları gri çizilir. Pikseller BGR'ye çevrilerek yazılır.
    """
    import cv2

    img = np.ascontiguousarray(image[..., ::-1]).copy()
    s = max(1, round(max(img.shape[:2]) / 800))
    uv = camera.project(vertices)
    Xc = vertices @ camera.R.T + camera.t
    n = np.cross(Xc[faces[:, 1]] - Xc[faces[:, 0]], Xc[faces[:, 2]] - Xc[faces[:, 0]])
    front = (n * Xc[faces].mean(1)).sum(1) < 0  # normal kameraya bakıyor
    wire = img.copy()
    cv2.polylines(wire, np.round(uv[faces[front]]).astype(np.int32), True, (255, 200, 0), 1, cv2.LINE_AA)
    img = cv2.addWeighted(wire, 0.35, img, 0.65, 0)
    used = np.ones(len(detected), bool) if used is None else used
    for (x, y), u in zip(detected, used):
        cv2.circle(img, (round(x), round(y)), 3 * s, (0, 255, 0) if u else (160, 160, 160), -1, cv2.LINE_AA)
    for x, y in projected:
        cv2.circle(img, (round(x), round(y)), 2 * s, (0, 0, 255), -1, cv2.LINE_AA)
    for (x0, y0), (x1, y1), u in zip(detected, projected, used):
        if u:
            cv2.line(img, (round(x0), round(y0)), (round(x1), round(y1)), (0, 255, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
