"""Videodan kare seçimi (OpenCV): ek görünümler için poz bazlı kareler.

Sahibi: D
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def extract_frames(video_path: Path, every_n: int = 5, max_frames: int = 60) -> list[np.ndarray]:
    """Videodan HxWx3 RGB kareler çıkarır."""
    raise NotImplementedError


def select_pose_frames(frames: list[np.ndarray], landmarker, target_yaws_deg: tuple[float, ...] = (-90, -45, 0, 45, 90)) -> dict[float, np.ndarray]:
    """Hedef yaw açılarına en yakın (ve en keskin) kareleri seçer."""
    raise NotImplementedError
