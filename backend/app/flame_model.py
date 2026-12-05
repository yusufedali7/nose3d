"""FLAME 2023 Open yükleme (PyTorch).

Sahibi: A

Varlıklar: backend/assets/flame/ (yolları tahmin etme, klasöre bak).
5023 vertex, metre, Y yukarı, Z öne. Vertex sırası FLAME sırasıdır ve korunur.
"""

from __future__ import annotations

from pathlib import Path

NUM_VERTICES = 5023


class FlameModel:
    """FLAME modeli: şekil (β), ifade ve poz parametrelerinden mesh üretir."""

    def __init__(self, asset_dir: Path, device: str = "cuda") -> None:
        """FLAME 2023 Open dosyalarını `asset_dir` altından yükler."""
        raise NotImplementedError

    @property
    def faces(self):
        """(F, 3) üçgen indeksleri."""
        raise NotImplementedError

    def forward(self, shape, expression=None, pose=None):
        """(B, 5023, 3) vertex konumlarını (metre) döndürür."""
        raise NotImplementedError


def load_flame(asset_dir: Path, device: str = "cuda") -> FlameModel:
    """Uygulama açılışında bir kez çağrılır (lifespan)."""
    raise NotImplementedError


def load_uv_template(asset_dir: Path):
    """FLAME UV şablonunu döndürür: (uv koordinatları, uv yüzleri)."""
    raise NotImplementedError
