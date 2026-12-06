"""TypeScript burun aracı portu için altın test verisi → frontend/src/lib/__fixtures__/noseTools.golden.json.

Sahibi: A. Kullanım: python backend/tools/export_nose_golden.py
Kafalar: ortalama FLAME + rastgele β kafası (p01 benzeri şekil çeşitliliği; GÖNÜLLÜ VERİSİ DEĞİL).
Vakalar: her temel araç min ve max, 3 araçlı kombinasyon (rotate + radial_x + axis), sapma %100, burun uzunluğu.
Boyutu küçük tutmak için: base yalnızca araçların dokunduğu vertex'ler (+ pivot) için, float32 olarak
(Python ve TS aynı float32 girdiden başlar); beklenen çıktı yalnızca hareket eden vertex'ler için.
Referans: backend/app/nose_regions.py `apply_tools` (float64).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.flame_model import FlameModel  # noqa: E402
from app.nose_regions import CORE_TOOL_IDS, apply_tools, build_nose_regions  # noqa: E402

OUT = BACKEND.parent / "frontend" / "src" / "lib" / "__fixtures__" / "noseTools.golden.json"
COMBO = {"dorsal_hump": -2.0, "tip_rotation": 10.0, "alar_base_width": -3.0}


def head(fl: FlameModel, beta: np.ndarray | None) -> np.ndarray:
    with torch.no_grad():
        V = fl(shape=None if beta is None else torch.as_tensor(beta, dtype=torch.float32)[None])
        V = (V - fl.eye_midpoint(V)[:, None])[0].numpy()
    return V.astype(np.float32)


def f32(x: np.float32) -> float:
    """float32'yi geri döndüren en kısa ondalık (JS Float32Array ile birebir aynı değer)."""
    return float(str(np.float32(x)))


def export_head(name: str, V32: np.ndarray, faces: np.ndarray) -> dict:
    V = V32.astype(np.float64)
    regions = build_nose_regions(V, faces)
    used = set()
    for t in regions["tools"]:
        used.update(t["vertices"])
        if "pivot_vertex" in t["direction"]:
            used.add(t["direction"]["pivot_vertex"])
    used = sorted(used)
    cases = []
    tools = {t["id"]: t for t in regions["tools"]}
    specs = [(f"{tid}@{side}", {tid: tools[tid][side]}) for tid in CORE_TOOL_IDS for side in ("min", "max")]
    specs += [("combo3", COMBO), ("deviation@100", {"deviation": 100.0}), ("nose_length@max", {"nose_length": tools["nose_length"]["max"]})]
    for cname, edits in specs:
        out = apply_tools(V, regions, edits)
        moved = np.where(np.abs(out - V).max(1) > 0)[0]
        cases.append({"name": cname, "edits": edits, "moved": moved.tolist(),
                      "expected": [[round(float(c), 10) for c in out[i]] for i in moved]})
    return {"name": name, "vertex_count": int(len(V)), "base_vertices": used,
            "base": [[f32(c) for c in V32[i]] for i in used], "regions": regions, "cases": cases}


def main() -> None:
    fl = FlameModel(BACKEND / "assets", device="cpu")
    beta = np.zeros(300)
    beta[:20] = np.random.default_rng(2026).normal(0, 1, 20)
    heads = [export_head("mean", head(fl, None), fl.faces), export_head("random_beta", head(fl, beta), fl.faces)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = {"about": "backend/tools/export_nose_golden.py ile üretildi; elle düzenleme. Birim metre.",
           "tolerance_m": 1e-6, "heads": heads}
    OUT.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    n = sum(len(h["cases"]) for h in heads)
    print(f"Yazıldı: {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {n} vaka)")


if __name__ == "__main__":
    main()
