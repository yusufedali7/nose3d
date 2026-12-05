"""Testler için sentetik mesh ve kamera (FLAME dosyaları gelene kadar)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Cam:
    R: np.ndarray
    t: np.ndarray
    focal: float
    image_size: tuple[int, int]


def uv_sphere(radius=0.1, n_lat=32, n_lon=64):
    """Enlem-boylam küresi: (vertices, faces, uv). Dikişte vertex'ler çoğaltılmıştır; faces = uv_faces."""
    verts, uvs = [], []
    for i in range(n_lat + 1):
        theta = np.pi * i / n_lat  # 0 = üst
        for j in range(n_lon + 1):
            phi = 2 * np.pi * j / n_lon
            # phi=π → +Z (kameraya bakan ön yüz)
            verts.append([radius * np.sin(theta) * np.sin(phi), radius * np.cos(theta), -radius * np.sin(theta) * np.cos(phi)])
            uvs.append([j / n_lon, 1 - i / n_lat])
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * (n_lon + 1) + j
            b, c, d = a + n_lon + 1, a + 1, a + n_lon + 2
            faces += [[a, c, b], [c, d, b]]  # dışa bakan CCW
    return np.array(verts), np.array(faces), np.array(uvs)


FLIP = np.diag([1.0, -1.0, -1.0])  # GL → OpenCV kamera ekseni (fit.FLIP ile aynı)


def front_camera(distance=0.5, focal=800.0, size=(800, 800)) -> Cam:
    """Orijine +Z'den bakan kamera, fit.Camera kuralında (OpenCV: X_cv = R·X + t, z ileri)."""
    return Cam(R=FLIP.copy(), t=np.array([0.0, 0.0, distance]), focal=focal, image_size=size)


def gradient_image(size=(800, 800)) -> np.ndarray:
    H, W = size
    ys, xs = np.mgrid[0:H, 0:W]
    return np.stack([xs * 255.0 / (W - 1), ys * 255.0 / (H - 1), np.full_like(xs, 128.0)], axis=-1).astype(np.uint8)


def yaw_camera(yaw_deg: float, distance=0.5, focal=800.0, size=(800, 800)) -> Cam:
    """Orijin etrafında Y ekseninde döndürülmüş kafaya bakan kamera (OpenCV kuralı)."""
    a = np.radians(yaw_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return Cam(R=FLIP @ Ry, t=np.array([0.0, 0.0, distance]), focal=focal, image_size=size)


def two_spheres():
    """Büyük küre (orijin, r=0.1; UV sol yarı) + önünde küçük küre (z=0.2, r=0.04; UV sağ yarı)."""
    v1, f1, uv1 = uv_sphere(0.1)
    v2, f2, uv2 = uv_sphere(0.04, 16, 32)
    v2 = v2 + np.array([0.0, 0.0, 0.2])
    uv = np.concatenate([uv1 * [0.5, 1], uv2 * [0.5, 1] + [0.5, 0]])
    return np.concatenate([v1, v2]), np.concatenate([f1, f2 + len(v1)]), uv, len(v1)
