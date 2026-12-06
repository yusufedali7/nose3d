"""Fit testleri: sentetik render üzerinde fit hatayı düşürür ve kuralları korur (assets/ yoksa atlanır)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

BACKEND = Path(__file__).resolve().parents[1]
ASSETS = BACKEND / "assets"
pytestmark = pytest.mark.skipif(not any(ASSETS.rglob("face_landmarker.task")), reason="varlıklar yok")


@pytest.fixture(scope="module")
def synth():
    sys.path.insert(0, str(BACKEND / "tools"))
    from render_synthetic import render, vertex_colors
    from scipy.spatial.transform import Rotation

    from app.fit import VIEW_YAW_DEG, Camera, _rvec_from_euler
    from app.flame_model import load_flame
    from app.landmarks import Landmarks

    fl = load_flame(ASSETS)
    beta = np.zeros(300, np.float32)
    beta[:10] = np.random.default_rng(7).normal(0, 1, 10)
    with torch.no_grad():
        V = fl(shape=torch.as_tensor(beta, device=fl.device)[None])
        V = (V - fl.eye_midpoint(V)[:, None])[0].cpu().numpy().astype(float)
    lm = Landmarks(ASSETS, fl.mp_landmark_indices)
    dets = {}
    for view, yaw in VIEW_YAW_DEG.items():
        R = Rotation.from_rotvec(_rvec_from_euler(yaw, 0, 0)).as_matrix()
        dets[view] = lm.detect(render(V, fl.faces, vertex_colors(fl, V), Camera.from_head_pose(R, np.array([0, -0.01, -0.6]), 900.0, (768, 576))))
    return fl, dets


def test_fit_reduces_error(synth):
    from app.fit import fit_detections

    fl, dets = synth
    rigid = fit_detections(fl, dets, rigid_only=True)
    full = fit_detections(fl, dets)
    assert full.loss_history[-1] < full.loss_history[0]
    assert np.mean(list(full.px_error.values())) < np.mean(list(rigid.px_error.values()))
    assert max(full.px_error.values()) < 10
    assert full.vertices.shape == (5023, 3)


def test_cameras_and_frame(synth):
    from app.fit import fit_detections

    fl, dets = synth
    res = fit_detections(fl, dets)
    eyes = (res.vertices[fl.masks["left_eyeball"]].mean(0) + res.vertices[fl.masks["right_eyeball"]].mean(0)) / 2
    assert np.abs(eyes).max() < 1e-5  # orijin gözlerin ortası
    assert res.vertices[fl.masks["nose"], 2].max() > 0.03  # burun +Z
    for view, cam in res.cameras.items():
        # OpenCV kamerası: kafa kameranın önünde (+Z); right45'te kafa +Y etrafında pozitif dönmüş
        assert cam.t[2] > 0.2
        yaw = cam.yaw_deg
        assert abs(yaw - {"front": 0, "right45": 45, "left45": -45}[view]) < 12


def test_fit_multiview_contract(synth):
    """main.py sözleşmesi: fit_multiview(flame, {görünüm: (478,3)}, {görünüm: (H,W)}) + eye_centers."""
    from app.fit import _angles_from_points, fit_multiview

    fl, dets = synth
    lms = {v: np.concatenate([d.points478, d.depth478[:, None]], 1) for v, d in dets.items()}
    for v, yaw in {"front": 0, "right45": 45, "left45": -45}.items():
        a = _angles_from_points(fl, lms[v])[0]
        assert abs(a - yaw) < 15, (v, a)
    res = fit_multiview(fl, lms, {v: d.image_size for v, d in dets.items()})
    assert res.vertices.shape == (5023, 3) and max(res.px_error.values()) < 10
    assert res.eye_centers.shape == (2, 3)
    assert 0.05 < np.linalg.norm(res.eye_centers[0] - res.eye_centers[1]) < 0.08


def test_fit_presets(synth):
    """NOSE3D_FIT_PRESET: ava256 (varsayılan) 100 bileşende kalır; legacy eski değerlere döner ve 300 bileşene çıkar."""
    import app.fit as fm

    fl, dets = synth
    assert fm.FIT_PRESET == "ava256"
    assert (fm.SHAPE_PRIOR, fm.SHAPE_COMPONENTS, fm.W_NOSE, fm.W_EYE_MOUTH) == (1e-5, 100, 8.0, 1.0)
    r = fm.fit_detections(fl, dets)
    assert r.steps_ms["shape300"] == 0 and np.all(r.shape[100:] == 0)
    try:
        fm.set_preset("legacy")
        assert (fm.SHAPE_PRIOR, fm.SHAPE_COMPONENTS, fm.W_NOSE, fm.W_EYE_MOUTH) == (1e-4, 300, 3.0, 2.0)
        assert fm.fit_detections(fl, dets).steps_ms["shape300"] > 0
    finally:
        fm.set_preset("ava256")
    with pytest.raises(ValueError):
        fm.set_preset("yok")


def test_video_views_share_focal_and_leave_photo_fit_alone(synth, monkeypatch):
    """video_<i> görünümleri kendi ortak odaklarını alır; video yokken VIDEO_VIEW_WEIGHT sonucu değiştirmez."""
    import app.fit as fm

    fl, dets = synth
    monkeypatch.setattr(fm, "VIDEO_VIEW_WEIGHT", 0.0)
    a = fm.fit_detections(fl, dets)
    monkeypatch.setattr(fm, "VIDEO_VIEW_WEIGHT", 0.5)
    b = fm.fit_detections(fl, dets)
    assert np.array_equal(a.vertices, b.vertices)
    c = fm.fit_detections(fl, {**dets, "video_0": dets["front"], "video_1": dets["right45"]})
    assert c.cameras["video_0"].focal == c.cameras["video_1"].focal
    assert c.cameras["video_0"].focal != c.cameras["front"].focal
    monkeypatch.setattr(fm, "VIDEO_VIEW_WEIGHT", 0.0)
    assert "video_0" not in fm.fit_detections(fl, {**dets, "video_0": dets["front"]}).cameras

def test_lmk_correction_default_on_loads_bundled_offsets(monkeypatch):
    """Varsayılan: paketteki lmk_correction.json (Ava256 ortalaması, 40 landmark) yüklenir."""
    import app.fit as fm

    off = fm.load_lmk_offset(fm.LMK_CORRECTION_DEFAULT)
    assert off.shape == (105, 3)
    assert int((np.abs(off).sum(1) > 0).sum()) == 40
    assert np.abs(off).max() < 0.006  # metre; en büyük düzeltme < 6 mm
    monkeypatch.setattr(fm, "LMK_CORRECTION_PATH", str(fm.LMK_CORRECTION_DEFAULT))
    assert np.array_equal(fm.load_lmk_offset(), off)
    for v in ("off", "OFF", "0", "none"):
        assert fm.load_lmk_offset(v) is None


def test_lmk_correction_off_is_identical_to_uncorrected_fit(synth, monkeypatch):
    """NOSE3D_LMK_CORRECTION=off → eski fit ile birebir aynı; açıkken farklı ama makul."""
    import app.fit as fm

    fl, dets = synth
    base = fm.fit_detections(fl, dets, lmk_offset=None)
    monkeypatch.setattr(fm, "LMK_CORRECTION_PATH", "off")
    off = fm.fit_detections(fl, dets)  # "env" → off
    assert np.array_equal(off.vertices, base.vertices)
    monkeypatch.setattr(fm, "LMK_CORRECTION_PATH", str(fm.LMK_CORRECTION_DEFAULT))
    on = fm.fit_detections(fl, dets)
    d = np.linalg.norm(on.vertices - base.vertices, axis=1)
    assert 0 < d.max() < 0.02
