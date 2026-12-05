"""Dışa aktarma: trimesh ile gömülü dokulu GLB + nose_regions.json.

Sahibi: B

Birim metre, Y yukarı, Z öne. Vertex sırası FLAME sırası (5023) korunur — frontend
burun araçları vertex indekslerine dayanır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def export_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    texture: np.ndarray,
    out_path: Path,
) -> Path:
    """Gömülü dokulu GLB yazar (trimesh TextureVisuals)."""
    raise NotImplementedError


def write_nose_regions(regions: dict, out_path: Path) -> Path:
    """contracts/nose_regions.schema.json'a uyan JSON'u yazar."""
    raise NotImplementedError
