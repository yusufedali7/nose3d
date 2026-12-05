"""check.py (minimal v0.1): yüz yok, poz yönü, bulanıklık (assets/ yoksa atlanır)."""

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1]
ASSETS = BACKEND / "assets"
pytestmark = pytest.mark.skipif(not any(ASSETS.rglob("face_landmarker.task")), reason="varlıklar yok")


@pytest.fixture(scope="module")
def shot():
    sys.path.insert(0, str(BACKEND / "tools"))
    from render_synthetic import render, vertex_colors
    from scipy.spatial.transform import Rotation

    from app.fit import Camera, _rvec_from_euler
    from app.flame_model import load_flame

    fl = load_flame(ASSETS, device="cpu", warmup=False)
    V = fl.v_template
    V = (V - fl.eye_midpoint(V[None])[0]).numpy().astype(float)
    cols = vertex_colors(fl, V)

    def f(yaw):
        R = Rotation.from_rotvec(_rvec_from_euler(yaw, 0, 0)).as_matrix()
        return render(V, fl.faces, cols, Camera.from_head_pose(R, np.array([0, 0, -0.5]), 900.0, (768, 576)))

    return f


def test_no_face():
    from app.check import check_images

    issues = check_images({"front": np.full((480, 640, 3), 128, np.uint8)})
    assert [i["code"] for i in issues] == ["NO_FACE"] and issues[0]["view"] == "front"
    assert issues[0]["message_tr"]


def test_pose_direction(shot):
    from app.check import check_image

    right = shot(45)
    assert "POSE" not in [i["code"] for i in check_image("right45", right)]
    assert "POSE" in [i["code"] for i in check_image("left45", right)]
    assert "POSE" in [i["code"] for i in check_image("front", right)]


def test_blur(shot):
    import cv2

    from app.check import check_image

    blurred = cv2.GaussianBlur(shot(0), (0, 0), 6)
    assert "BLUR" in [i["code"] for i in check_image("front", blurred)]
