"""UV doku pişirme: fotoğraflar → FLAME UV haritası.

Sahibi: B

v1: ön görünüm izdüşümü + normal·kamera görünürlüğü.
v2: 3 görünüm ağırlıklı harmanlama, renk eşleme, dikiş yumuşatma, delik doldurma.
Dikkat: UV v-flip.
"""

from __future__ import annotations

import numpy as np


def bake_texture(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    uv_faces: np.ndarray,
    images: dict[str, np.ndarray],
    cameras: dict,
    size: int = 2048,
) -> np.ndarray:
    """Fotoğraflardan (size, size, 3) uint8 RGB doku üretir.

    Args:
        vertices: (5023, 3) metre.
        faces: (F, 3) vertex indeksleri.
        uv: (U, 2) UV koordinatları.
        uv_faces: (F, 3) UV indeksleri.
        images: görünüm → HxWx3 RGB.
        cameras: görünüm → `fit.Camera`.
        size: doku çözünürlüğü (1024–2048).
    """
    raise NotImplementedError


def fill_holes(texture: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Hiçbir görünümün görmediği texel'leri ten rengi + inpainting ile doldurur."""
    raise NotImplementedError
