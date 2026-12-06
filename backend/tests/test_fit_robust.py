"""Sağlamlık: görünüm başına başlangıç yaw'ı (ters adlı dosyalar, ±90 profiller, güvenilmez MediaPipe yaw'ı)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from app.fit import SWAP_MIN_YAW_DEG, init_yaw

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@pytest.mark.parametrize(
    ("view", "mp_yaw", "expected"),
    [
        ("front", -3.0, -3.0),  # yakın → MediaPipe (gerçek açı)
        ("right45", 27.0, 27.0),  # p01: kişi 45° yerine ~27° dönmüş
        ("left45", -33.8, -33.8),
        ("right45", -33.8, -33.8),  # ters adlı dosya: MediaPipe'ın yönü korunur (eskiden +45 → yanlış yanak)
        ("left45", 27.2, 27.2),
        ("right45", 80.0, 45.0),  # aynı yönde ama aşırı: MediaPipe güvenilmez → ad
        ("right45", -(SWAP_MIN_YAW_DEG - 1), 45.0),  # ters ama zayıf (≈ önden): ad
        ("front", 40.0, 0.0),  # önde ters yön diye bir şey yok: ad
        ("right90", 55.0, 55.0),  # profil adı tabloda yok: MediaPipe
        ("left90", -60.0, -60.0),
    ],
)
def test_init_yaw(view, mp_yaw, expected):
    assert init_yaw(view, mp_yaw) == pytest.approx(expected)


@pytest.mark.skipif(not list(ASSETS.rglob("flame2023_Open.pkl")), reason="FLAME varlıkları yok")
def test_swapped_names_keep_visible_side():
    """right45 adlı ama sol yanağı gösteren (yaw −40°) fotoğrafta kayba GÖRÜNEN taraf girer; fit yönü bulur."""
    from scipy.spatial.transform import Rotation

    from app.fit import Camera, _det_from_points, _Problem, _rvec_from_euler, fit_detections, visible_mask
    from app.flame_model import load_flame

    flame = load_flame(ASSETS, device="cuda" if torch.cuda.is_available() else "cpu", warmup=False)
    with torch.no_grad():
        L = flame.landmarks(flame.v_template[None])[0]
        L = (L - flame.eye_midpoint(flame.v_template[None])).cpu().numpy().astype(np.float64)
    dets = {}
    for name, yaw in {"front": 0.0, "right45": -40.0, "left45": 40.0}.items():  # sağ/sol dosyalar ters
        R = Rotation.from_rotvec(_rvec_from_euler(yaw, 0, 0)).as_matrix()
        cam = Camera.from_head_pose(R, np.array([0, 0, -0.6]), 1000.0, (1024, 768))
        dets[name] = _det_from_points(cam.project(L), np.zeros(len(L)), (1024, 768), (yaw, 0.0, 0.0))

    prob = _Problem(flame, dets, ["front", "right45", "left45"])
    used = prob.w.cpu().numpy() > 0
    assert np.array_equal(used[1], visible_mask(flame, -40.0) & used[0])  # sol yanak görünür → o taraf
    assert np.array_equal(used[2], visible_mask(flame, 40.0) & used[0])

    res = fit_detections(flame, dets, rigid_only=True, lmk_offset=None)  # tam FLAME noktaları: düzeltmesiz
    assert res.cameras["right45"].yaw_deg == pytest.approx(-40, abs=3)
    assert res.cameras["left45"].yaw_deg == pytest.approx(40, abs=3)
    assert max(res.px_error.values()) < 2.0
