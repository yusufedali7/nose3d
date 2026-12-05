import copy

import numpy as np
import pytest
import trimesh

from app.export import export_glb, export_obj, split_uv_seams, validate_nose_regions, write_nose_regions
from synthetic import uv_sphere

REGIONS = {
    "version": 1,
    "units": "meters",
    "vertex_count": 5023,
    "landmarks": {"pronasale": 0, "subnasale": 0, "nasion": 0, "alare_l": 0, "alare_r": 0},
    "tools": [
        {
            "id": "dorsal_hump",
            "label_tr": "Burun sırtı kemeri",
            "unit": "mm",
            "min": -4, "max": 2, "default": 0,
            "view": "right90",
            "symmetric": False,
            "vertices": [10, 11],
            "weights": [1.0, 0.5],
            "direction": {"type": "axis", "axis": [0, 0, 1]},
        }
    ],
}


def seam_mesh():
    """Küre: vertex'leri birleştirip UV'yi ayrı indeksle (FLAME gibi v ≠ vt)."""
    v, f, uv = uv_sphere(n_lat=8, n_lon=12)
    merged, inverse = np.unique(np.round(v, 9), axis=0, return_inverse=True)
    return merged, inverse.reshape(-1)[f], uv, f


def test_split_uv_seams_keeps_order():
    v, faces, uv, uv_faces = seam_mesh()
    vert_src, uv_src, new_faces = split_uv_seams(faces, uv_faces, len(v))
    assert np.array_equal(vert_src[: len(v)], np.arange(len(v)))
    assert len(vert_src) > len(v)  # dikişte kopya var
    # her yüz köşesi doğru vertex + UV'yi gösteriyor
    assert np.array_equal(vert_src[new_faces], faces)
    assert np.allclose(uv[uv_src[new_faces]], uv[uv_faces])


def test_glb_roundtrip_preserves_flame_order(tmp_path):
    v, faces, uv, uv_faces = seam_mesh()
    tex = np.full((64, 64, 3), 200, np.uint8)
    path = export_glb(v, faces, uv, uv_faces, tex, tmp_path / "head.glb")
    assert path.read_bytes()[:4] == b"glTF"
    loaded = trimesh.load(path, process=False, force="mesh")
    assert np.allclose(loaded.vertices[: len(v)], v, atol=1e-6)
    assert loaded.visual.material.baseColorTexture is not None


def test_obj_mtl_png(tmp_path):
    v, faces, uv, uv_faces = seam_mesh()
    tex = np.full((64, 64, 3), 200, np.uint8)
    obj = export_obj(v, faces, uv, uv_faces, tex, tmp_path)
    assert (tmp_path / "head.mtl").exists() and (tmp_path / "head.png").exists()
    lines = obj.read_text().splitlines()
    assert sum(l.startswith("v ") for l in lines) == len(v)
    loaded = trimesh.load(obj, process=False, force="mesh")
    assert loaded.faces.shape == faces.shape


def test_nose_regions_valid(tmp_path):
    out = write_nose_regions(REGIONS, tmp_path / "nose_regions.json")
    assert out.exists()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(vertex_count=5000),
        lambda r: r["tools"][0].update(weights=[1.0]),
        lambda r: r["tools"][0].update(vertices=[5023], weights=[1.0]),
        lambda r: r["tools"][0].update(default=5),
        lambda r: r["tools"][0]["direction"].pop("axis"),
        lambda r: r["landmarks"].pop("nasion"),
    ],
)
def test_nose_regions_invalid(mutate):
    bad = copy.deepcopy(REGIONS)
    mutate(bad)
    with pytest.raises(ValueError):
        validate_nose_regions(bad)
