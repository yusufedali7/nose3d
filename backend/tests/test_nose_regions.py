"""Burun bölgeleri testleri: şema, mm/derece doğruluğu, simetri, uç değerlerde gerilme, dikiş (assets/ yoksa atlanır)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SEAMS = Path(__file__).resolve().parents[2] / "frontend" / "public" / "sample" / "head_seams.json"
pytestmark = pytest.mark.skipif(not any(ASSETS.rglob("flame2023_Open.pkl")), reason="FLAME varlıkları yok")
MM = 1e-3
TOL = 0.05 * MM


@pytest.fixture(scope="module")
def flame():
    from app.flame_model import FlameModel

    return FlameModel(ASSETS, device="cpu")


def _head(flame, beta=None):
    with torch.no_grad():
        V = flame(shape=None if beta is None else torch.as_tensor(beta, dtype=torch.float32)[None])
        return (V - flame.eye_midpoint(V)[:, None])[0].numpy().astype(np.float64)


@pytest.fixture(scope="module")
def heads(flame):
    """Ortalama kafa + 3 rastgele β kafası (ilk 20 bileşen ~ N(0, 1))."""
    rng = np.random.default_rng(7)
    out = [_head(flame)]
    for _ in range(3):
        b = np.zeros(300)
        b[:20] = rng.normal(0, 1, 20)
        out.append(_head(flame, b))
    return out


@pytest.fixture(scope="module")
def mean_regions(flame, heads):
    from app.nose_regions import build_nose_regions

    return build_nose_regions(heads[0], flame.faces)


def _tool(regions, tid):
    return next(t for t in regions["tools"] if t["id"] == tid)


def _peak(tool):
    return tool["vertices"][int(np.argmax(tool["weights"]))]


def test_schema_and_ids(mean_regions):
    from app.export import validate_nose_regions
    from app.nose_regions import CORE_TOOL_IDS, EXTRA_TOOL_IDS

    validate_nose_regions(mean_regions)
    assert [t["id"] for t in mean_regions["tools"]] == list(CORE_TOOL_IDS + EXTRA_TOOL_IDS)
    for t in mean_regions["tools"]:
        assert len(t["vertices"]) == len(t["weights"]) > 0
        assert max(t["weights"]) <= 1.0 and min(t["weights"]) > 0


def test_anchors_in_nose_and_mirrored(flame, heads):
    from app.nose_regions import load_anchors

    V, A = heads[0], load_anchors()["anchors"]
    nose = set(flame.nose_mask.tolist())
    assert all(i in nose for k, i in A.items() if k != "nasion")  # nasion maskenin hemen üstünde (gözler arası)
    for k in A:
        if k.endswith("_l"):
            l, r = V[A[k]], V[A[k[:-2] + "_r"]]
            assert l[0] > 0 > r[0] and abs(l[0] + r[0]) < 1.5 * MM and abs(l[1] - r[1]) < 1.5 * MM, k
    assert V[A["nasion"], 1] > V[A["rhinion"], 1] > V[A["supratip"], 1] > V[A["pronasale"], 1] > V[A["subnasale"], 1]
    assert V[A["pronasale"], 2] == V[list(A.values()), 2].max()  # uç en önde


@pytest.mark.parametrize("tid", ["dorsal_hump", "tip_projection", "radix", "nose_length", "columella", "supratip"])
def test_axis_mm_tools_move_peak_exactly(mean_regions, heads, tid):
    from app.nose_regions import apply_tools

    V, tool = heads[0], _tool(mean_regions, tid)
    p = _peak(tool)
    for val in (2.0, -2.0, tool["min"], tool["max"]):
        D = np.linalg.norm(apply_tools(V, mean_regions, {tid: val}) - V, axis=1)
        assert abs(D[p] - abs(val) * MM) < TOL, (tid, val, D[p])
        assert D.max() <= abs(val) * MM + TOL  # hiçbir vertex ayardan fazla hareket etmez


@pytest.mark.parametrize("tid,anchor", [("tip_width", "tip"), ("alar_base_width", "alar_base"), ("dorsal_width", "dorsum"),
                                        ("alar_flare", "alare")])
def test_width_tools_change_width_exactly_and_symmetric(mean_regions, heads, tid, anchor):
    from app.nose_regions import apply_tools

    V, A, tool = heads[0], mean_regions["landmarks"], _tool(mean_regions, tid)
    l, r = A[anchor + "_l"], A[anchor + "_r"]
    for val in (2.0, -2.0, tool["min"], tool["max"]):
        V2 = apply_tools(V, mean_regions, {tid: val})
        dw = (V2[l, 0] - V2[r, 0]) - (V[l, 0] - V[r, 0])
        assert abs(dw - val * MM) < TOL, (tid, val, dw)  # TOPLAM genişlik değeri kadar değişir
        assert abs((V2[l, 0] - V[l, 0]) + (V2[r, 0] - V[r, 0])) < 1e-9  # iki yan eşit ve zıt
    # sol/sağ ayna vertex'leri (karşılıklı en yakın, < 1.5 mm) benzer ağırlık alır
    from scipy.spatial import cKDTree

    w = np.zeros(len(V))
    w[tool["vertices"]] = tool["weights"]
    d, j = cKDTree(V).query(V * [-1, 1, 1])
    pairs = np.where((d < 1.5 * MM) & (j[j] == np.arange(len(V))) & (w > 0.05))[0]
    assert len(pairs) > 5
    assert np.abs(w[pairs] - w[j[pairs]]).max() < 0.15
    assert tool["symmetric"] is True


def test_tip_rotation_degrees_and_sign(mean_regions, heads):
    from app.nose_regions import apply_tools

    V, A = heads[0], mean_regions["landmarks"]
    tool = _tool(mean_regions, "tip_rotation")
    piv, tip = V[A["subnasale"]], A["pronasale"]
    assert tool["direction"]["pivot_vertex"] == A["subnasale"]
    for val in (5.0, -15.0, 15.0):
        V2 = apply_tools(V, mean_regions, {"tip_rotation": val})
        a, b = V[tip] - piv, V2[tip] - piv
        ang = np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
        assert abs(ang - abs(val)) < 0.1 and abs(np.linalg.norm(a) - np.linalg.norm(b)) < 1e-9
        assert np.sign(V2[tip, 1] - V[tip, 1]) == np.sign(val)  # + değer → uç yukarı


def test_deviation_straightens_midline(flame, heads):
    from app.nose_regions import apply_tools, build_nose_regions, load_anchors

    V = heads[0].copy()
    A = load_anchors()["anchors"]
    d = np.linalg.norm(V - V[A["rhinion"]], axis=1)
    V[:, 0] += 2 * MM * np.exp(-np.square(d / (15 * MM)))  # burnu 2 mm sola eğ
    R = build_nose_regions(V, flame.faces)
    assert _tool(R, "deviation")["symmetric"] is False
    V2 = apply_tools(V, R, {"deviation": 100})
    for k in ("rhinion", "supratip", "pronasale"):
        assert abs(V2[A[k], 0]) < 0.35 * MM < abs(V[A[k], 0]), k
    half = apply_tools(V, R, {"deviation": 50})
    assert abs(half[A["rhinion"], 0] - V[A["rhinion"], 0] / 2) < 0.3 * MM


def test_range_ends_no_edge_stretch_over_30pct(flame, heads):
    from app.nose_regions import _edges, apply_tools, build_nose_regions

    E = _edges(flame.faces)
    for V in heads:
        R = build_nose_regions(V, flame.faces)
        L0 = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        for t in R["tools"]:
            for val in (t["min"], t["max"]):
                if val == 0:
                    continue
                V2 = apply_tools(V, R, {t["id"]: val})
                L = np.linalg.norm(V2[E[:, 0]] - V2[E[:, 1]], axis=1)
                s = np.abs(L / L0 - 1).max()
                assert s < 0.30, (t["id"], val, s)


def test_all_tools_together_finite_and_order_independent(mean_regions, heads):
    from app.nose_regions import apply_tools

    V = heads[0]
    vals = {t["id"]: t["max"] for t in mean_regions["tools"]}
    a = apply_tools(V, mean_regions, vals)
    b = apply_tools(V, {"tools": mean_regions["tools"][::-1], **{k: v for k, v in mean_regions.items() if k != "tools"}}, vals)
    assert np.isfinite(a).all() and np.allclose(a, b)


@pytest.mark.skipif(not SEAMS.exists(), reason="head_seams.json yok")
def test_regions_contain_no_uv_seam_vertices(mean_regions):
    dup = set(json.loads(SEAMS.read_text(encoding="utf-8"))["duplicate_of"])
    for t in mean_regions["tools"]:
        assert not dup & set(t["vertices"]), t["id"]


def test_metric_scaled_head(flame, heads):
    """main.py bölgeleri metrik ölçekli mesh'te kurar: mm hâlâ mm, bölge benzer."""
    from app.nose_regions import apply_tools, build_nose_regions

    V = heads[1] * 1.12
    R = build_nose_regions(V, flame.faces)
    t = _tool(R, "tip_projection")
    D = np.linalg.norm(apply_tools(V, R, {"tip_projection": 2.0}) - V, axis=1)
    assert abs(D[_peak(t)] - 2 * MM) < TOL
