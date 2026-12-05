"""MediaPipe Face Landmarker ile yüz noktaları (görünüm başına 478 nokta).

Sahibi: A

Model dosyası: backend/assets/mediapipe/face_landmarker.task (scripts/download_assets.md).
Landmark yalnızca 0° ve ±45° görünümlerde kullanılır; ±90°'de sadece siluet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

NUM_LANDMARKS = 478


def load_landmarker(model_path: Path):
    """Face Landmarker'ı uygulama açılışında bir kez yükler (lifespan)."""
    raise NotImplementedError


def detect_landmarks(landmarker, image: np.ndarray) -> np.ndarray | None:
    """Görüntüdeki yüz noktalarını bulur.

    Args:
        landmarker: `load_landmarker` çıktısı.
        image: HxWx3 RGB uint8.

    Returns:
        (478, 3) piksel koordinatları (x, y) + göreli derinlik; yüz yoksa None.
    """
    raise NotImplementedError


def save_debug_overlay(image: np.ndarray, landmarks: np.ndarray, out_path: Path) -> None:
    """Landmark'ları fotoğrafın üstüne çizip debug PNG kaydeder."""
    raise NotImplementedError
