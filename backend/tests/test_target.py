"""Hedefe benzet: ölçümler, çözücü, /target uç noktası.

Stub testleri varlık gerektirmez (sentetik burun + basit araçlar); FLAME testleri assets/ yoksa atlanır.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from app import nose_metrics as nm
from app import target
from app.nose_regions import apply_tools

ASSETS = Path(__file__).resolve().parents[1] / "assets"
HAS_FLAME = any(ASSETS.rglob("flame2023_Open.pkl")) if ASSETS.exists() else False
# FLAME testleri yüz referans noktaları (face_anchors) doğrulanıp yazılana kadar anlamsız: atlanır.
FLAME_READY = HAS_FLAME and nm.face_anchors_ready()


# ----------------------------------------------------------------------------- sentetik (stub) burun
STUB_POINTS = {  # metre; y yukarı, z öne, +x kişinin solu
    "glabella": (0, 0.010, 0.010), "nasion": (0, 0.0, 0.008), "rhinion": (0, -0.020, 0.022),
    "supratip": (0, -0.035, 0.030), "pronasale": (0, -0.045, 0.035), "columella": (0, -0.050, 0.028),
    "subnasale": (0, -0.055, 0.018), "labrale_superius": (0, -0.070, 0.020), "menton": (0, -0.120, 0.010),
    "alare_l": (0.017, -0.050, 0.015), "alare_r": (-0.017, -0.050, 0.015),
    "alar_crease_l": (0.015, -0.048, 0.012), "alar_crease_r": (-0.015, -0.048, 0.012),
    "alar_base_l": (0.013, -0.054, 0.012), "alar_base_r": (-0.013, -0.054, 0.012),
    "tip_l": (0.006, -0.044, 0.032), "tip_r": (-0.006, -0.044, 0.032),
    "dorsum_l": (0.005, -0.020, 0.018), "dorsum_r": (-0.005, -0.020, 0.018),
    "endocanthion_l": (0.016, 0.0, 0.0), "endocanthion_r": (-0.016, 0.0, 0.0),
    "d1": (0, -0.008, 0.013), "d2": (0, -0.014, 0.018), "d3": (0, -0.027, 0.026), "d4": (0, -0.040, 0.033),
}
FACE = ("glabella", "labrale_superius", "menton", "endocanthion_l", "endocanthion_r")


@pytest.fixture()
def stub(monkeypatch):
    names = list(STUB_POINTS)
    idx = {n: i for i, n in enumerate(names)}
    V = np.zeros((5023, 3))
    V[: len(names)] = np.array([STUB_POINTS[n] for n in names])
    doc = {
        "anchors": {n: idx[n] for n in names if n not in FACE and not n.startswith("d")},
        "face_anchors": {n: idx[n] for n in FACE},
        "midline": [idx[n] for n in ("nasion", "d1", "d2", "rhinion", "d3", "supratip", "d4", "pronasale",
                                     "columella", "subnasale")],
        "profile_midline": [idx[n] for n in ("rhinion", "d2", "d1", "nasion", "glabella")],
    }
    monkeypatch.setattr(nm, "load_anchors", lambda: doc)

    def t(tid, unit, lo, hi, verts, weights, direction):
        return {"id": tid, "unit": unit, "min": lo, "max": hi, "default": 0, "vertices": [idx[v] for v in verts],
                "weights": weights, "direction": direction}

    regions = {"tools": [
        t("dorsal_hump", "mm", -5, 4, ["d2", "rhinion", "d3", "dorsum_l", "dorsum_r"], [0.6, 1, 0.6, 0.8, 0.8],
          {"type": "axis", "axis": [0, 0, 1]}),
        t("tip_rotation", "deg", -25, 25, ["pronasale", "columella", "supratip", "d4", "tip_l", "tip_r"],
          [1, 1, 0.5, 0.7, 1, 1], {"type": "rotate", "axis": [-1, 0, 0], "pivot_vertex": idx["subnasale"]}),
        t("alar_base_width", "mm", -5, 4, ["alare_l", "alare_r", "alar_crease_l", "alar_crease_r"],
          [0.5, 0.5, 0.4, 0.4], {"type": "radial_x"}),
        t("tip_width", "mm", -3.5, 2, ["tip_l", "tip_r"], [0.5, 0.5], {"type": "radial_x"}),
    ]}
    return V, regions


def _values(problem: target.Problem, V: np.ndarray) -> dict[str, float]:
    return dict(zip(nm.ALL_METRICS, nm.mesh_values(V)))


# ----------------------------------------------------------------------------- ölçüm tanımları
def test_metrics_scale_and_rotation_invariant(stub):
    V, _ = stub
    m0 = nm.mesh_values(V)
    c, s = np.cos(0.3), np.sin(0.3)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])  # baş eğimi (pitch): profil düzleminde dönme
    assert np.allclose(nm.mesh_values(2.5 * V @ R.T), m0, atol=1e-9)


def test_tools_move_expected_metrics(stub):
    V, regions = stub
    m0 = dict(zip(nm.ALL_METRICS, nm.mesh_values(V)))
    up = dict(zip(nm.ALL_METRICS, nm.mesh_values(apply_tools(V, regions, {"tip_rotation": 10}))))
    assert up["nasolabial_angle"] > m0["nasolabial_angle"] + 3  # uç kalkınca nazolabial açı büyür
    hump = dict(zip(nm.ALL_METRICS, nm.mesh_values(apply_tools(V, regions, {"dorsal_hump": -3}))))
    assert hump["hump_ratio"] < m0["hump_ratio"]
    narrow = dict(zip(nm.ALL_METRICS, nm.mesh_values(apply_tools(V, regions, {"alar_base_width": -2}))))
    # radial_x tepe ağırlığı 0.5 → toplam genişlik value mm değişir: 34 mm → 32 mm
    assert narrow["alar_intercanthal"] == pytest.approx(m0["alar_intercanthal"] * 32 / 34, rel=1e-6)


# ----------------------------------------------------------------------------- çözücü
TRUE = {"dorsal_hump": -2.0, "tip_rotation": 6.0, "alar_base_width": -1.5}


def _recover(V, regions, true=TRUE):
    """Gerçek değerler uygulanır, ölçülür; çözücü ölçümlerden araçları bulur. Taban kafada güvenilmez ölçüm
    (ör. ortalama FLAME'de nazofrontal) üründe olduğu gibi hedefe katılmaz."""
    unreliable = {k for k, m in nm.from_mesh(V).items() if not m.reliable}
    targets = {k: v for k, v in _values(None, apply_tools(V, regions, true)).items() if k not in unreliable}
    out = target.solve(target.Problem(V, regions, {}), targets=targets)
    return out


def test_recovery_stub(stub):
    V, regions = stub
    out = _recover(V, regions)
    print("stub geri kazanım:", {k: out["tools"][k] for k in out["tools"]}, "ms:", out["ms"])
    assert abs(out["tools"]["dorsal_hump"] - TRUE["dorsal_hump"]) <= 0.5
    assert abs(out["tools"]["alar_base_width"] - TRUE["alar_base_width"]) <= 0.5
    assert abs(out["tools"]["tip_rotation"] - TRUE["tip_rotation"]) <= 2.0
    assert abs(out["tools"]["tip_width"]) <= 0.5
    assert out["ms"] < 2000


def test_mode_b_in_range_changes_nothing(stub):
    V, regions = stub
    m = _values(None, V)
    ranges = {k: (v - 0.05 * abs(v) - 0.01, v + 0.05 * abs(v) + 0.01) for k, v in m.items()}
    out = target.solve(target.Problem(V, regions, {"dorsal_hump": 0.0}), ranges=ranges)
    assert out["changed"] == {} and out["unreachable"] == []


def test_mode_b_out_of_range_moves_only_related_tools(stub):
    V, regions = stub
    m = _values(None, V)
    ranges = {"nasolabial_angle": (m["nasolabial_angle"] + 5, m["nasolabial_angle"] + 12)}
    problem = target.Problem(V, regions, {})
    out = target.solve(problem, ranges=ranges)
    _, J = problem.jacobian(problem.x0)
    row = J[nm.ALL_METRICS.index("nasolabial_angle")]
    related = {i for i, g in zip(problem.ids, row) if abs(g) > 1e-3}
    assert out["changed"] and set(out["changed"]) <= related
    assert out["unreachable"] == []
    row_after = next(r for r in out["metrics"] if r["id"] == "nasolabial_angle")
    assert ranges["nasolabial_angle"][0] - 1 <= row_after["after"] <= ranges["nasolabial_angle"][1] + 1


def test_unreachable_target_reports_and_clamps(stub):
    V, regions = stub
    m = _values(None, V)
    out = target.solve(target.Problem(V, regions, {}), targets={"nasolabial_angle": m["nasolabial_angle"] + 80})
    assert "nasolabial_angle" in out["unreachable"]
    assert out["tools"]["tip_rotation"] == 25.0 and "tip_rotation" in out["tools_at_limit"]


def test_strength_interpolates(stub):
    V, regions = stub
    problem = target.Problem(V, regions, {})
    cur = problem.metrics(problem.x0)
    ref = {"nasolabial_angle": nm.Metric(float(cur[1] + 10), True, "photo:profile"),
           "goode_ratio": nm.Metric(None, False, "photo:profile", "poz")}
    t = target.photo_targets(cur, ref, 0.5)
    assert t == {"nasolabial_angle": pytest.approx(cur[1] + 5)}  # güvenilmez ölçüm hedefe katılmaz


def test_rounding_to_step(stub):
    V, regions = stub
    out = _recover(V, regions, {"dorsal_hump": -1.23, "tip_rotation": 3.3, "alar_base_width": 0})
    assert round(out["tools"]["dorsal_hump"] * 10) == pytest.approx(out["tools"]["dorsal_hump"] * 10)
    assert round(out["tools"]["tip_rotation"] * 2) == pytest.approx(out["tools"]["tip_rotation"] * 2)


# ----------------------------------------------------------------------------- 2D poz kuralları
def test_front_photo_as_profile_is_unreliable_not_error():
    pts = np.random.default_rng(0).uniform(100, 400, (478, 2))
    out = nm.from_detection(pts, yaw=4.0, view="profile")
    assert set(out) == set(nm.PROFILE_METRICS)
    assert all(not m.reliable and m.value is None and "profil" in m.reason for m in out.values())
    out = nm.from_detection(pts, yaw=40.0, view="front")
    assert all(not m.reliable and m.value is None for m in out.values())
    assert all(m.reliable for m in nm.from_detection(pts, yaw=3.0, view="front").values())


# ----------------------------------------------------------------------------- /target uç noktası
@pytest.fixture()
def client_with_stub(stub, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    V, regions = stub
    monkeypatch.setattr(main, "OUTPUTS_DIR", tmp_path)
    d = tmp_path / "m1"
    d.mkdir()
    np.save(d / "base_vertices.npy", V)
    (d / "nose_regions.json").write_text(json.dumps(regions), encoding="utf-8")

    class FakeDet:  # yan profil: noktalar stub'un (z, y) izdüşümü gibi
        def __init__(self, yaw):
            self.yaw = yaw
            self.points478 = np.random.default_rng(1).uniform(100, 400, (478, 2))

    class FakeLandmarks:
        yaw = 80.0

        def detect(self, img):
            return FakeDet(self.yaw)

    with TestClient(main.app) as c:
        main.app.state.models["landmarks"] = FakeLandmarks()
        yield c, tmp_path, main


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 150, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_target_reference_endpoint(client_with_stub):
    c, _, _ = client_with_stub
    r = c.post("/target", data={"model_id": "m1", "mode": "reference", "preset": "female", "current_values": "{}"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) >= {"tools", "metrics", "residual", "unreachable", "warnings", "notice", "used"}
    assert body["used"]["references"][0]["durum"].startswith("TASLAK")


THREE = lambda: {v: (f"{v}.png", _png(), "image/png") for v in ("front", "right45", "left45")}  # noqa: E731


@pytest.fixture()
def target_mesh_stub(client_with_stub, monkeypatch, stub):
    """_target_mesh (gerçek fit) yerine: hedef = stub kafada kemer −2 mm, uç +6°."""
    c, out_dir, main = client_with_stub
    V, regions = stub
    target_V = apply_tools(V, regions, {"dorsal_hump": -2.0, "tip_rotation": 6.0})
    calls = []

    def fake(images, warnings):
        calls.append(sorted(images))
        return target_V

    monkeypatch.setattr(main, "_target_mesh", fake)
    return c, out_dir, main, calls


def test_target_photo_privacy_nothing_written(target_mesh_stub):
    c, out_dir, _, calls = target_mesh_stub
    before = sorted(p.relative_to(out_dir) for p in out_dir.rglob("*"))
    r = c.post("/target", data={"model_id": "m1", "mode": "photo", "consent": "true", "strength": "1"}, files=THREE())
    assert r.status_code == 200, r.text
    after = sorted(p.relative_to(out_dir) for p in out_dir.rglob("*"))
    assert before == after  # hedef fotoğraflar ve hedef mesh diske yazılmadı
    assert calls == [["front", "left45", "right45"]]
    body = r.json()
    assert body["used"]["source"] == "photos_reconstruction"
    assert body["changed"]["dorsal_hump"]["to"] == pytest.approx(-2.0, abs=0.5)
    assert "Tıbbi öneri değildir" in body["notice"]


def test_target_photo_strength_zero_changes_nothing(target_mesh_stub):
    c, *_ = target_mesh_stub
    r = c.post("/target", data={"model_id": "m1", "mode": "photo", "consent": "true", "strength": "0"}, files=THREE())
    assert r.status_code == 200 and r.json()["changed"] == {}


def test_target_errors(target_mesh_stub, monkeypatch):
    c, _, main, _ = target_mesh_stub
    assert c.post("/target", data={"model_id": "../x", "mode": "reference"}).status_code == 404
    assert c.post("/target", data={"model_id": "yok", "mode": "reference"}).status_code == 404
    r = c.post("/target", data={"model_id": "m1", "mode": "photo"}, files=THREE())
    assert r.status_code == 400 and "onay" in r.json()["detail"]
    two = {k: v for k, v in THREE().items() if k != "left45"}
    r = c.post("/target", data={"model_id": "m1", "mode": "photo", "consent": "true"}, files=two)
    assert r.status_code == 400 and "sol 45" in r.json()["detail"]
    bad = {**THREE(), "front": ("f.png", b"bozuk", "image/png")}
    r = c.post("/target", data={"model_id": "m1", "mode": "photo", "consent": "true"}, files=bad)
    assert r.status_code == 400 and "front" in r.json()["detail"]
    monkeypatch.setattr(main, "TARGET_PHOTO_ENABLED", False)
    assert c.post("/target", data={"model_id": "m1", "mode": "photo", "consent": "true"}, files=THREE()).status_code == 501
    monkeypatch.setattr(main, "TARGET_ENABLED", False)
    assert c.post("/target", data={"model_id": "m1", "mode": "reference"}).status_code == 404


def test_target_reference_notice(client_with_stub):
    c, _, _ = client_with_stub
    r = c.post("/target", data={"model_id": "m1", "mode": "reference"})
    assert r.status_code == 200 and "referans aralıklarına" in r.json()["notice"]
    assert "Tıbbi öneri değildir" in r.json()["notice"]


def test_mesh_targets_excludes_unreliable_either_side(stub):
    V, _ = stub
    V2 = V.copy()
    V2[list(STUB_POINTS).index("glabella"), 2] = 0.005  # hedefte alın burun kökünün gerisinde
    targets, excluded, _ = target.mesh_targets(V, V2, 1.0)
    assert "nasofrontal_angle" not in targets and excluded["nasofrontal_angle"].startswith("Hedef modelde")
    targets, excluded, _ = target.mesh_targets(V2, V, 1.0)
    assert excluded["nasofrontal_angle"].startswith("Bu modelde")


def test_target_not_ready_without_face_anchors(client_with_stub, monkeypatch):
    c, _, _ = client_with_stub
    doc = dict(nm.load_anchors())
    doc.pop("face_anchors")
    monkeypatch.setattr(nm, "load_anchors", lambda: doc)
    r = c.post("/target", data={"model_id": "m1", "mode": "reference"})
    assert r.status_code == 501 and "yüz referans noktaları henüz tanımlı değil" in r.json()["detail"]


def test_repo_anchors_state_matches_gate():
    """Repodaki nose_anchors.json: face_anchors yoksa kapı kapalı (taslak), varsa tamamı tanımlı olmalı."""
    nm.load_anchors.cache_clear()
    doc = nm.load_anchors()
    assert nm.face_anchors_ready() == ("face_anchors" in doc)


# ----------------------------------------------------------------------------- gerçek FLAME kafası
@pytest.fixture(scope="module")
def flame_head():
    if not HAS_FLAME:
        pytest.skip("FLAME varlıkları yok")
    import torch

    from app.flame_model import FlameModel
    from app.nose_regions import build_nose_regions

    flame = FlameModel(ASSETS, device="cpu")
    with torch.no_grad():
        V = flame()
        V = (V - flame.eye_midpoint(V)[:, None])[0].numpy().astype(np.float64)
    return V, build_nose_regions(V, np.asarray(flame.faces))


@pytest.mark.skipif(not FLAME_READY, reason="FLAME varlıkları veya doğrulanmış face_anchors yok")
def test_recovery_flame(flame_head):
    """Gerçek kafa. (1) Yalnızca değiştirilen 3 araç serbestken araç değerleri geri gelmeli.
    (2) 12 araç serbestken çözüm tek değil (12 araç, 8 ölçüm): araçlar birebir beklenmez, ÖLÇÜMLER hedefe ulaşmalı."""
    V, regions = flame_head
    three = {**regions, "tools": [t for t in regions["tools"] if t["id"] in TRUE]}
    out3 = _recover(V, three)
    errs3 = {k: round(abs(out3["tools"][k] - v), 3) for k, v in TRUE.items()}
    out12 = _recover(V, regions)
    errs12 = {k: round(abs(out12["tools"][k] - v), 3) for k, v in TRUE.items()}
    print("3 araç hata:", errs3, "ms:", out3["ms"], "| 12 araç hata:", errs12, "ms:", out12["ms"],
          "residual:", out12["residual"])
    assert errs3["dorsal_hump"] <= 0.5 and errs3["alar_base_width"] <= 0.5 and errs3["tip_rotation"] <= 2.0
    assert out12["unreachable"] == [] and out12["residual"] < 0.1
    assert out3["ms"] < 2000 and out12["ms"] < 2000


@pytest.mark.skipif(not FLAME_READY, reason="FLAME varlıkları veya doğrulanmış face_anchors yok")
def test_flame_mean_metrics_plausible(flame_head):
    V, _ = flame_head
    m = nm.from_mesh(V)
    assert 90 < m["nasofrontal_angle"].value < 170
    assert 70 < m["nasolabial_angle"].value < 140
    assert 0.3 < m["goode_ratio"].value < 0.9
    assert 0.6 < m["alar_intercanthal"].value < 1.6


def test_dynamic_nasion_and_glabella_stub(stub):
    """Nasion profilden dinamik (en derin nokta); glabella nasion'un gerisindeyse nazofrontal güvenilmez."""
    V, _ = stub
    pts, _, unreliable = nm.mesh_points(V)
    assert np.allclose(pts["nasion"], STUB_POINTS["nasion"]) and unreliable == {}
    V2 = V.copy()
    gi = list(STUB_POINTS).index("glabella")
    V2[gi, 2] = 0.005  # glabella burun kökünün gerisine
    m = nm.from_mesh(V2)
    assert not m["nasofrontal_angle"].reliable and "güvenilir ölçülemedi" in m["nasofrontal_angle"].reason
    assert m["nasolabial_angle"].reliable and m["goode_ratio"].reliable


def test_goode_is_perpendicular_projection_not_euclidean(stub):
    V, _ = stub
    P = {k: np.array(v)[[2, 1]] for k, v in STUB_POINTS.items()}
    P["alar_crease"] = P["alar_crease_l"]
    n, prn, ac = P["nasion"], P["pronasale"], P["alar_crease"]
    d = ac - n
    perp = abs(d[0] * (prn[1] - n[1]) - d[1] * (prn[0] - n[0])) / np.linalg.norm(d)
    got = nm.profile_metrics(P, np.zeros((0, 2)))["goode_ratio"]
    assert got == pytest.approx(perp / np.linalg.norm(prn - n))
    assert got != pytest.approx(np.linalg.norm(prn - ac) / np.linalg.norm(prn - n))


# Doğrulama ölçütü: ortalama FLAME, hedefe katılan her ölçümde aralığın içinde ya da ±5° / ±0,03 yakınında.
MEAN_TOL = {"deg": 5.0, "ratio": 0.03}


@pytest.mark.skipif(not FLAME_READY, reason="FLAME varlıkları veya doğrulanmış face_anchors yok")
def test_mean_flame_within_reference_criterion(flame_head):
    from app.main import _reference_ranges

    V, _ = flame_head
    m = nm.from_mesh(V)
    print("ortalama FLAME:", {k: (round(v.value, 3), v.reliable) for k, v in m.items()})
    assert not m["nasofrontal_angle"].reliable  # ortalama kafada alın burun kökünden önde değil
    for preset in ("female", "male"):
        _, info = _reference_ranges(preset)
        for r in info:
            if not r["hedef"]:
                assert r["hedef_disi_neden"]  # hedef dışı ölçümün nedeni yazılı
                continue
            assert m[r["id"]].reliable
            tol = MEAN_TOL[r["unit"]]
            assert r["lo"] - tol <= m[r["id"]].value <= r["hi"] + tol, (preset, r["id"], m[r["id"]].value)


@pytest.mark.skipif(not FLAME_READY, reason="FLAME varlıkları veya doğrulanmış face_anchors yok")
@pytest.mark.parametrize("preset", ["female", "male"])
def test_reference_flame_lands_inside_and_is_stable(flame_head, preset):
    """Gerçek kafa, Mod B: sonuç aralığın içinde; uygulanmış değerlerle ikinci hesap hiçbir aracı değiştirmez."""
    from app.main import _reference_ranges

    V, regions = flame_head
    ranges, _ = _reference_ranges(preset)
    out = target.solve(target.Problem(V, regions, {}), ranges=ranges)
    assert out["unreachable"] == [] and out["ms"] < 2000
    # ortalama kafa: en fazla 2 araç, küçük (aralığının ≤ %20'si), hiçbiri sınırda değil
    tools = {t["id"]: t for t in regions["tools"]}
    print(preset, "değişen:", out["changed"])
    assert len(out["changed"]) <= 2 and out["tools_at_limit"] == []
    for k, c in out["changed"].items():
        assert abs(c["to"] - c["from"]) <= 0.2 * (tools[k]["max"] - tools[k]["min"]), (k, c)
    for row in out["metrics"]:
        if row["used"]:
            lo, hi = row["range"]
            assert lo <= row["after"] <= hi, row
    again = target.solve(target.Problem(V, regions, out["tools"]), ranges=ranges)
    assert again["changed"] == {}


# ----------------------------------------------------------------------------- Mod A (mesh → mesh), gerçek FLAME
def _flame_identity(seed: int):
    """Ortalama kafadan farklı, sabit tohumlu bir FLAME kimliği (ilk 20 şekil bileşeni ~N(0, 1))."""
    import torch

    from app.flame_model import FlameModel

    flame = FlameModel(ASSETS, device="cpu")
    shape = torch.as_tensor(np.random.default_rng(seed).normal(0, 1.0, (1, 20)), dtype=torch.float32)
    with torch.no_grad():
        V = flame(shape=shape)
        V = (V - flame.eye_midpoint(V)[:, None])[0].numpy().astype(np.float64)
    return V


def _match(V_a, regions, V_b, strength=1.0):
    targets, excluded, _ = target.mesh_targets(V_a, V_b, strength)
    return target.solve(target.Problem(V_a, regions, {}), targets=targets), targets, excluded


@pytest.mark.skipif(not FLAME_READY, reason="FLAME varlıkları veya doğrulanmış face_anchors yok")
def test_photo_mode_self_match_changes_nothing(flame_head):
    V, regions = flame_head
    out, _, _ = _match(V, regions, V.copy())
    assert out["changed"] == {}


@pytest.mark.skipif(not FLAME_READY, reason="FLAME varlıkları veya doğrulanmış face_anchors yok")
def test_photo_mode_a_to_b_moves_toward_b(flame_head):
    """A = ortalama kafa (kendi bölgeleri), B = farklı FLAME kimliği. A'nın hedeflenen ölçümleri B'ye yaklaşmalı."""
    from app.nose_regions import build_nose_regions

    V_a, _ = flame_head
    V_b = _flame_identity(7)
    import torch  # noqa: F401  (FlameModel yüklü)
    from app.flame_model import FlameModel

    regions_a = build_nose_regions(V_a, np.asarray(FlameModel(ASSETS, device="cpu").faces))
    out, targets, excluded = _match(V_a, regions_a, V_b)
    rows = {r["id"]: r for r in out["metrics"]}
    gap_before = {k: abs(rows[k]["before"] - t) for k, t in targets.items()}
    gap_after = {k: abs(rows[k]["after"] - t) for k, t in targets.items()}
    print("A→B hedef dışı:", excluded, "| değişen:", out["changed"], "| fark önce:",
          {k: round(v, 3) for k, v in gap_before.items()}, "| fark sonra:", {k: round(v, 3) for k, v in gap_after.items()})
    assert sum(gap_after.values()) < 0.5 * sum(gap_before.values())
    assert out["changed"]


@pytest.mark.skipif(not FLAME_READY, reason="FLAME varlıkları veya doğrulanmış face_anchors yok")
def test_photo_mode_mean_head_as_target_is_reasonable(flame_head):
    """B (farklı kimlik) → hedef ortalama kafa: sınıra dayanan araç olmamalı."""
    from app.flame_model import FlameModel
    from app.nose_regions import build_nose_regions

    V_mean, _ = flame_head
    V_b = _flame_identity(7)
    regions_b = build_nose_regions(V_b, np.asarray(FlameModel(ASSETS, device="cpu").faces))
    out, _, excluded = _match(V_b, regions_b, V_mean)
    print("B→ortalama değişen:", out["changed"], "| sınırda:", out["tools_at_limit"], "| hedef dışı:", list(excluded))
    assert out["tools_at_limit"] == []



def test_target_model_mode_rejects_bad_or_same_id():
    """mode=model (hedef = sunucudaki başka model): geçersiz hedef kimliği 404, aynı kimlik 400; fotoğraf işlenmez."""
    from fastapi.testclient import TestClient

    from app import main

    c = TestClient(main.app)
    r = c.post("/target", data={"model_id": "yok-boyle-model", "mode": "model", "target_model_id": "../x"})
    assert r.status_code in (404, 501)
    r = c.post("/target", data={"model_id": "ayni-model", "mode": "model", "target_model_id": "ayni-model"})
    assert r.status_code in (400, 404, 501)
    r = c.post("/target", data={"model_id": "x", "mode": "yanlis"})
    assert r.status_code in (400, 404)
