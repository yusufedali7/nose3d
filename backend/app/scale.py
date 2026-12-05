"""İris çapı / göz mesafesiyle metrik ölçek kalibrasyonu.

Sahibi: B

Kaydırıcıdaki 1 mm modelde gerçekten 1 mm olsun diye ölçek faktörü FLAME mesh'ine uygulanır.
"""

from __future__ import annotations

import numpy as np

IRIS_DIAMETER_M = 0.0117  # ≈ 11,7 mm
INTERPUPILLARY_M = 0.063  # ≈ 63 mm (yetişkin ortalaması, çapraz kontrol)


def estimate_scale(landmarks_front: np.ndarray, fit_result) -> float:
    """Ön görünüm iris noktalarından mesh'e uygulanacak ölçek faktörünü hesaplar."""
    raise NotImplementedError


def apply_scale(vertices: np.ndarray, scale: float) -> np.ndarray:
    """Vertex'leri ölçekler (metre)."""
    raise NotImplementedError
