"""assets/ içindeki FLAME varlıklarını inceler; gerekirse flame_uv.npz üretir.

Sahibi: A. Kullanım: python backend/tools/flame_inspect.py
FLAME_texture.npz'den YALNIZCA vt/ft okunur (npz üyeleri tembel yüklenir; 1.2 GB tex_dir/mean okunmaz).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.flame_model import _load_pickle, find_asset  # noqa: E402

ASSETS = BACKEND / "assets"


def shape_of(x):
    return x.shape if hasattr(x, "shape") else type(x).__name__


def main() -> None:
    d = _load_pickle(find_asset(ASSETS, "flame2023_Open.pkl"))
    print("FLAME anahtarları:", {k: shape_of(v) for k, v in d.items()})
    m = _load_pickle(find_asset(ASSETS, "FLAME_masks.pkl"))
    print("Maskeler:", {k: len(v) for k, v in m.items()})
    e = np.load(find_asset(ASSETS, "mediapipe_landmark_embedding.npz"))
    print("MediaPipe embedding:", {k: e[k].shape for k in e.files})
    try:
        uv_path = find_asset(ASSETS, "flame_uv.npz")
    except FileNotFoundError:
        t = np.load(find_asset(ASSETS, "FLAME_texture.npz"))
        uv_path = ASSETS / "flame_uv.npz"
        np.savez(uv_path, vt=t["vt"], ft=t["ft"])
        print("Yazıldı:", uv_path)
    uv = np.load(uv_path)
    print("UV:", {k: uv[k].shape for k in uv.files})


if __name__ == "__main__":
    main()
