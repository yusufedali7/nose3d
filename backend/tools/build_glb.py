"""Ortalama FLAME kafası → düz gri GLB (C'nin görüntüleyicisi için).

Sahibi: A. Kullanım: python backend/tools/build_glb.py [--out frontend/public/sample/head.glb]

- Vertex 0..5022 = FLAME sırası; UV dikiş kopyaları sona eklenir. Kopya → FLAME indeksi eşlemesi
  `<out>_seams.json` içindedir (araçlar bir FLAME vertex'ini taşırken kopyalarını da taşımalı).
- Orijin = gözlerin ortası, Y yukarı, Z öne, +X kişinin solu, metre.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.flame_model import NUM_VERTICES, load_flame, load_uv_template, split_uv_seams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "frontend/public/sample/head.glb")
    args = ap.parse_args()

    flame = load_flame(BACKEND / "assets")
    with torch.no_grad():
        v = flame()  # β = ifade = poz = 0
        err = (v[0] - flame.v_template).abs().max().item()
        assert err < 1e-6, f"Sıfır parametrede şablondan sapma: {err}"
        v = v - flame.eye_midpoint(v)[:, None]
    v = v[0].cpu().numpy().astype(np.float64)

    vt, ft = load_uv_template(BACKEND / "assets")
    src, uv_idx, faces = split_uv_seams(flame.faces, ft)
    assert (src[:NUM_VERTICES] == np.arange(NUM_VERTICES)).all()

    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (64, 64), (200, 200, 200)), metallicFactor=0.0, roughnessFactor=0.8
    )
    mesh = trimesh.Trimesh(v[src], faces, visual=trimesh.visual.TextureVisuals(uv=vt[uv_idx], material=mat), process=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.out)

    seams = {
        "flame_vertex_count": NUM_VERTICES,
        "total_vertex_count": int(len(src)),
        "duplicate_of": src[NUM_VERTICES:].tolist(),  # glb vertex 5023+i → FLAME vertex duplicate_of[i]
    }
    seam_path = args.out.with_name(args.out.stem + "_seams.json")
    seam_path.write_text(json.dumps(seams), encoding="utf-8")

    back = trimesh.load(args.out, force="mesh", process=False)
    assert np.allclose(back.vertices[:NUM_VERTICES], v, atol=1e-6), "GLB vertex sırası bozuldu"
    nose = flame.masks["nose"]
    print(f"{args.out}: {len(back.vertices)} vertex ({len(src) - NUM_VERTICES} dikiş kopyası), {len(back.faces)} yüz")
    print(f"boyut (m): {np.ptp(v, 0).round(3)}, burun ucu z: {v[nose, 2].max():.4f}, "
          f"dikişteki burun vertex'i: {np.isin(src[NUM_VERTICES:], nose).sum()}")
    print("Yazıldı:", seam_path)


if __name__ == "__main__":
    main()
