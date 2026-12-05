"""Fotoğraf kontrolleri (yüz var mı, bulanıklık, poz, karanlık, küçük yüz).

Sahibi: D + B

Çıktı biçimi contracts/api.md → POST /check `issues` listesi:
{"view": "front", "code": "NO_FACE|BLUR|POSE|DARK|SMALL_FACE", "message_tr": "..."}
"""

from __future__ import annotations

import numpy as np

ISSUE_CODES = ("NO_FACE", "BLUR", "POSE", "DARK", "SMALL_FACE")
VIEWS = ("front", "right45", "left45", "right90", "left90")


def check_image(view: str, image: np.ndarray) -> list[dict]:
    """Tek bir görüntüyü kontrol eder.

    Args:
        view: "front" | "right45" | "left45" | "right90" | "left90".
        image: HxWx3 RGB uint8.

    Returns:
        Sorun listesi (boşsa görüntü uygun).
    """
    raise NotImplementedError


def check_images(images: dict[str, np.ndarray]) -> list[dict]:
    """Tüm görünümleri kontrol eder; `check_image` sonuçlarını birleştirir."""
    raise NotImplementedError
