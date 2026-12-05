"""Dışa aktarma: trimesh ile gömülü dokulu GLB, OBJ+MTL+PNG ve nose_regions.json.

Sahibi: B

Birim metre, Y yukarı, Z öne. Vertex sırası FLAME sırası (5023) korunur — frontend
burun araçları vertex indekslerine dayanır.

GLB'de vertex başına tek UV olduğundan UV dikişlerindeki vertex'ler çoğaltılır:
ilk V vertex her zaman FLAME sırasıdır (indeks i = FLAME vertex i), dikiş kopyaları
V'den sonra eklenir. Kopyaların kaynağı `split_uv_seams` çıktısındaki `vert_src`'dedir.
OBJ'de v/vt ayrı indekslendiği için çoğaltma yoktur.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh  # modül seviyesinde: ilk istekte import gecikmesi olmasın
from PIL import Image

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"


def split_uv_seams(faces: np.ndarray, uv_faces: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex başına tek UV'ye indirger, ilk `n_vertices` sırasını koruyarak.

    Returns:
        vert_src: (M,) her çıktı vertex'inin kaynak vertex indeksi; vert_src[:n_vertices] = arange.
        uv_src: (M,) her çıktı vertex'inin UV indeksi.
        new_faces: (F, 3) çıktı vertex indeksleri.
    """
    faces = np.asarray(faces, dtype=np.int64)
    uv_faces = np.asarray(uv_faces, dtype=np.int64)
    uv_src = np.full(n_vertices, -1, dtype=np.int64)
    vert_src = list(range(n_vertices))
    extra_uv: list[int] = []
    pair_to_new: dict[tuple[int, int], int] = {}
    new_faces = np.empty_like(faces)
    for fi in range(faces.shape[0]):
        for k in range(3):
            v, t = int(faces[fi, k]), int(uv_faces[fi, k])
            if uv_src[v] == -1:
                uv_src[v] = t
                new_faces[fi, k] = v
            elif uv_src[v] == t:
                new_faces[fi, k] = v
            else:
                idx = pair_to_new.get((v, t))
                if idx is None:
                    idx = n_vertices + len(extra_uv)
                    pair_to_new[(v, t)] = idx
                    vert_src.append(v)
                    extra_uv.append(t)
                new_faces[fi, k] = idx
    uv_src[uv_src == -1] = 0  # hiçbir yüzde olmayan vertex
    return np.asarray(vert_src, dtype=np.int64), np.concatenate([uv_src, np.asarray(extra_uv, dtype=np.int64)]), new_faces


def export_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    uv_faces: np.ndarray,
    texture: np.ndarray,
    out_path: Path,
) -> Path:
    """Gömülü dokulu GLB yazar (trimesh, process=False → vertex sırası korunur)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    vert_src, uv_src, new_faces = split_uv_seams(faces, uv_faces, vertices.shape[0])
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.asarray(texture, dtype=np.uint8)),
        metallicFactor=0.0,
        roughnessFactor=1.0,
    )
    visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv)[uv_src], material=material)
    mesh = trimesh.Trimesh(vertices=vertices[vert_src], faces=new_faces, visual=visual, process=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path, file_type="glb")
    return out_path


def export_obj(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    uv_faces: np.ndarray,
    texture: np.ndarray,
    out_dir: Path,
    name: str = "head",
) -> Path:
    """OBJ + MTL + PNG yazar. `v` satırları FLAME sırasında (vertex çoğaltma yok)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(texture, dtype=np.uint8)).save(out_dir / f"{name}.png")
    (out_dir / f"{name}.mtl").write_text(
        f"newmtl skin\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {name}.png\n", encoding="utf-8"
    )
    f1 = np.asarray(faces, dtype=np.int64) + 1
    t1 = np.asarray(uv_faces, dtype=np.int64) + 1
    lines = [f"mtllib {name}.mtl", "o head"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in np.asarray(vertices)]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in np.asarray(uv)]
    lines.append("usemtl skin")
    lines += [f"f {a}/{ta} {b}/{tb} {c}/{tc}" for (a, b, c), (ta, tb, tc) in zip(f1, t1)]
    obj_path = out_dir / f"{name}.obj"
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path


@lru_cache(maxsize=1)
def _nose_regions_validator():
    from jsonschema import Draft202012Validator

    schema = json.loads((CONTRACTS_DIR / "nose_regions.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_nose_regions(regions: dict) -> None:
    """contracts/nose_regions.schema.json + şemanın ifade edemediği kurallar. Hata → ValueError."""
    errors = [
        f"{'/'.join(map(str, e.absolute_path)) or '<kök>'}: {e.message}"
        for e in _nose_regions_validator().iter_errors(regions)
    ]
    for i, tool in enumerate(regions.get("tools", []) if isinstance(regions.get("tools"), list) else []):
        tid = tool.get("id", i)
        if len(tool.get("vertices", [])) != len(tool.get("weights", [])):
            errors.append(f"tools/{tid}: vertices ve weights uzunlukları farklı")
        lo, hi, d = tool.get("min"), tool.get("max"), tool.get("default")
        if all(isinstance(x, (int, float)) for x in (lo, hi, d)) and not lo <= d <= hi:
            errors.append(f"tools/{tid}: min <= default <= max değil")
    if errors:
        raise ValueError("nose_regions.json geçersiz:\n" + "\n".join(errors))


def write_nose_regions(regions: dict, out_path: Path) -> Path:
    """Doğrulayıp contracts/nose_regions.schema.json'a uyan JSON'u yazar."""
    validate_nose_regions(regions)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(regions, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
