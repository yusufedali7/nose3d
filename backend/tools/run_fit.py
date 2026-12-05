"""Tek kişi için landmark + çok açılı fit + overlay + fitted.glb.

Sahibi: A. Kullanım: python backend/tools/run_fit.py data/dev/<kişi>
Çıktı: debug/<kişi>/{front,right45,left45}_overlay.png, fitted.glb (+ fitted_seams.json), fit.json.
fitted.glb: vertex 0..5022 = FLAME sırası, UV dikiş kopyaları sona; düz gri doku; orijin gözlerin ortası.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))
from app.fit import _models, fit_multiview  # noqa: E402
from app.flame_model import NUM_VERTICES, load_uv_template, split_uv_seams  # noqa: E402
from debug_overlay import find_views  # noqa: E402


def export_gray_glb(vertices: np.ndarray, faces: np.ndarray, asset_dir: Path, out: Path) -> None:
    import trimesh
    from PIL import Image

    vt, ft = load_uv_template(asset_dir)
    src, uv_idx, f = split_uv_seams(faces, ft)
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (64, 64), (200, 200, 200)), metallicFactor=0.0, roughnessFactor=0.8
    )
    mesh = trimesh.Trimesh(vertices[src], f, visual=trimesh.visual.TextureVisuals(uv=vt[uv_idx], material=mat),
                           process=False)
    mesh.export(out)
    seams = {"flame_vertex_count": NUM_VERTICES, "total_vertex_count": int(len(src)),
             "duplicate_of": src[NUM_VERTICES:].tolist()}
    out.with_name(out.stem + "_seams.json").write_text(json.dumps(seams), encoding="utf-8")
    back = trimesh.load(out, force="mesh", process=False)
    assert np.allclose(back.vertices[:NUM_VERTICES], vertices, atol=1e-6), "GLB vertex sırası bozuldu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("person_dir", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asset_dir = BACKEND / "assets"
    views = find_views(args.person_dir)
    if "front" not in views:
        sys.exit(f"{args.person_dir}: front.(jpg|png) yok")
    out = BACKEND.parent / "debug" / args.person_dir.name

    t0 = time.perf_counter()
    flame, _ = _models(asset_dir)
    load_ms = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    res = fit_multiview(views, asset_dir=asset_dir, debug_dir=out)
    fit_ms = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    export_gray_glb(res.vertices, flame.faces, asset_dir, out / "fitted.glb")
    export_ms = round((time.perf_counter() - t0) * 1000)

    info = {
        "views": {v: str(p) for v, p in views.items()},
        "px_error": res.px_error,
        "focal_px": next(iter(res.cameras.values())).focal,
        "cameras": {v: c.to_dict() for v, c in res.cameras.items()},
        "steps_ms": res.steps_ms,
        "fit_total_ms (landmark+fit+overlay)": fit_ms,
        "model_load_ms": load_ms,
        "export_ms": export_ms,
        "shape_norm": float(np.linalg.norm(res.shape)),
    }
    (out / "fit.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"model yükleme {load_ms} ms (sunucuda bir kez) | landmark+fit+overlay {fit_ms} ms | glb {export_ms} ms")
    print("aşamalar (ms):", res.steps_ms)
    print("ortalama hata (px):", {k: round(v, 2) for k, v in res.px_error.items()})
    print("Yazıldı:", out)


if __name__ == "__main__":
    main()
