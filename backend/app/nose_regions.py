"""Burun bölgeleri tanımı (araç başına vertex + ağırlık + yön).

Sahibi: C + A

Çıktı: contracts/nose_regions.schema.json. Araç kimlikleri, birimler ve aralıklar plan §8.1–8.2.
"""

from __future__ import annotations

import numpy as np

# 6 temel araç (plan §8.1)
CORE_TOOL_IDS = ("dorsal_hump", "tip_projection", "tip_rotation", "tip_width", "alar_base_width", "dorsal_width")
# 6 ek araç (plan §8.2)
EXTRA_TOOL_IDS = ("radix", "nose_length", "columella", "alar_flare", "deviation", "supratip")


def build_nose_regions(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Fit edilmiş mesh için nose_regions.json içeriğini üretir.

    Args:
        vertices: (5023, 3) metre.
        faces: (F, 3).

    Returns:
        {"version": 1, "units": "meters", "vertex_count": 5023, "landmarks": {...}, "tools": [...]}
    """
    raise NotImplementedError
