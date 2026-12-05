"""Çok açılı FLAME fit: ortak şekil + görünüm başına poz/kamera.

Sahibi: A

Sıra: önce rijit poz, sonra şekil β + ortak odak uzaklığı.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Camera:
    """Görünüm başına kamera: dönme R (3x3), öteleme t (3,), odak uzaklığı (piksel)."""

    R: np.ndarray
    t: np.ndarray
    focal: float
    image_size: tuple[int, int]  # (H, W)


@dataclass
class FitResult:
    vertices: np.ndarray  # (5023, 3) metre
    shape: np.ndarray  # β
    cameras: dict[str, Camera] = field(default_factory=dict)  # görünüm → kamera
    loss_history: list[float] = field(default_factory=list)


def fit_multiview(flame, landmarks_by_view: dict[str, np.ndarray], image_sizes: dict[str, tuple[int, int]]) -> FitResult:
    """Landmark'lardan çok açılı FLAME fit.

    Args:
        flame: `FlameModel`.
        landmarks_by_view: görünüm → (478, 3) MediaPipe noktaları (0° ve ±45°).
        image_sizes: görünüm → (H, W).
    """
    raise NotImplementedError
