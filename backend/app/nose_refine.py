"""Burun iyileştirme: FLAME burun maskesinde vertex ofsetleri + siluet kaybı.

Sahibi: A

Burnu kişiye özgü yapan adım (plan §3.1 ★). ±45° ve ±90° siluet/profil kaybı + pürüzsüzlük.
"""

from __future__ import annotations

import numpy as np


def extract_silhouette(image: np.ndarray, view: str) -> np.ndarray:
    """Görüntüden yüz/profil siluet maskesi (HxW bool) çıkarır."""
    raise NotImplementedError


def refine_nose(flame, fit_result, images: dict[str, np.ndarray], nose_mask: np.ndarray) -> np.ndarray:
    """Burun bölgesindeki vertex'leri siluetlere oturtur.

    Args:
        flame: `FlameModel`.
        fit_result: `fit.FitResult`.
        images: görünüm → HxWx3 RGB.
        nose_mask: burun vertex indeksleri (FLAME maskesi).

    Returns:
        (5023, 3) güncellenmiş vertex'ler (metre).
    """
    raise NotImplementedError
