"""İris çapı / göz mesafesiyle metrik ölçek kalibrasyonu.

Sahibi: B

Kaydırıcıdaki 1 mm modelde gerçekten 1 mm olsun diye ölçek faktörü FLAME mesh'ine uygulanır.

Yöntem: ön fotoğrafta iris çapı (px) ≈ 11,7 mm kabul edilir → px/mm oranı bulunur →
göz bebekleri arası mesafe (IPD) metreye çevrilir. Bu tahmin makul aralık dışındaysa
yetişkin ortalaması 63 mm kullanılır. Ölçek = hedef IPD / mesh'teki IPD.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IRIS_DIAMETER_M = 0.0117  # ≈ 11,7 mm
INTERPUPILLARY_M = 0.063  # ≈ 63 mm (yetişkin ortalaması, çapraz kontrol)
IPD_PLAUSIBLE_M = (0.052, 0.075)  # bu aralık dışındaki iris tahmini güvenilmez sayılır

# MediaPipe Face Landmarker (478 nokta) iris indeksleri: merkez + 4 kenar noktası
IRIS_A = (468, 469, 470, 471, 472)
IRIS_B = (473, 474, 475, 476, 477)


@dataclass
class ScaleEstimate:
    scale: float  # mesh'e uygulanacak çarpan
    target_ipd_m: float  # kullanılan gerçek IPD (metre)
    ipd_from_iris_m: float | None  # irisle bulunan IPD (geçersizse None)
    iris_px: float  # ortalama iris çapı (px)
    ipd_px: float  # iris merkezleri arası (px)
    source: str  # "iris" | "ipd_prior"


def iris_measurements(landmarks: np.ndarray) -> tuple[float, float]:
    """(ortalama iris çapı px, iris merkezleri arası px) döndürür.

    Args:
        landmarks: (478, 2|3) MediaPipe noktaları, piksel koordinatında (yalnızca x, y kullanılır).
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.shape[0] < 478:
        raise ValueError(f"478 landmark bekleniyordu, gelen: {lm.shape[0]}")
    xy = lm[:, :2]
    diameters = []
    for c, p1, p2, p3, p4 in (IRIS_A, IRIS_B):
        diameters.append(np.linalg.norm(xy[p1] - xy[p3]))  # yatay
        diameters.append(np.linalg.norm(xy[p2] - xy[p4]))  # dikey
    iris_px = float(np.mean(diameters))
    ipd_px = float(np.linalg.norm(xy[IRIS_A[0]] - xy[IRIS_B[0]]))
    return iris_px, ipd_px


def estimate_scale(landmarks_front: np.ndarray, mesh_ipd_m: float) -> ScaleEstimate:
    """Ön görünüm iris noktalarından mesh'e uygulanacak ölçek faktörünü hesaplar.

    Args:
        landmarks_front: (478, 2|3) ön fotoğraf MediaPipe noktaları (piksel).
        mesh_ipd_m: fit edilmiş mesh'te iki göz merkezi arası mesafe (metre).
    """
    if mesh_ipd_m <= 0:
        raise ValueError("mesh_ipd_m pozitif olmalı")
    iris_px, ipd_px = iris_measurements(landmarks_front)

    ipd_from_iris = ipd_px * IRIS_DIAMETER_M / iris_px if iris_px > 0 else None
    if ipd_from_iris is not None and IPD_PLAUSIBLE_M[0] <= ipd_from_iris <= IPD_PLAUSIBLE_M[1]:
        target, source = ipd_from_iris, "iris"
    else:
        target, source, ipd_from_iris = INTERPUPILLARY_M, "ipd_prior", None

    return ScaleEstimate(
        scale=target / mesh_ipd_m,
        target_ipd_m=target,
        ipd_from_iris_m=ipd_from_iris,
        iris_px=iris_px,
        ipd_px=ipd_px,
        source=source,
    )


def apply_scale(vertices: np.ndarray, scale: float, center: np.ndarray | None = None) -> np.ndarray:
    """Vertex'leri `center` etrafında ölçekler (metre). Varsayılan merkez orijin (= gözlerin ortası)."""
    v = np.asarray(vertices, dtype=np.float64)
    c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
    return (v - c) * scale + c
