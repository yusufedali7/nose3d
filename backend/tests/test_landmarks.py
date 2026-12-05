"""Landmark testleri: render edilmiş FLAME kafasında 478/105 nokta ve yaw işareti (assets/ yoksa atlanır)."""

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1]
ASSETS = BACKEND / "assets"
pytestmark = pytest.mark.skipif(not any(ASSETS.rglob("face_landmarker.task")), reason="varlıklar yok")


@pytest.fixture(scope="module")
def setup():
    sys.path.insert(0, str(BACKEND / "tools"))
    from render_synthetic import render, vertex_colors
    from scipy.spatial.transform import Rotation

    from app.fit import Camera, _rvec_from_euler
    from app.flame_model import load_flame
    from app.landmarks import Landmarks

    fl = load_flame(ASSETS, device="cpu")
    V = fl.v_template
    V = (V - fl.eye_midpoint(V[None])[0]).numpy().astype(float)

    def shot(yaw):
        R = Rotation.from_rotvec(_rvec_from_euler(yaw, 0, 0)).as_matrix()
        return render(V, fl.faces, vertex_colors(fl, V), Camera.from_head_pose(R, np.array([0, 0, -0.6]), 900.0, (768, 576)))

    return Landmarks(ASSETS, fl.mp_landmark_indices), shot


def test_counts_and_order(setup):
    lm, shot = setup
    d = lm.detect(shot(0))
    assert d is not None
    assert d.points478.shape == (478, 2) and d.points105.shape == (105, 2)
    assert np.allclose(d.points105, d.points478[lm.landmark_indices])
    assert d.image_size == (768, 576)
    assert abs(d.yaw) < 10


@pytest.mark.parametrize("yaw", [45, -45])
def test_yaw_sign(setup, yaw):
    lm, shot = setup
    d = lm.detect(shot(yaw))
    assert d is not None and np.sign(d.yaw) == np.sign(yaw) and abs(d.yaw) > 25
