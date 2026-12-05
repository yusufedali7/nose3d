"""benchmark_nose geometri yardımcıları: benzerlik hizalaması ve kamera yaw işareti (veri gerektirmez)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_nose import cam_yaw_pitch, umeyama  # noqa: E402


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    R = Rotation.from_euler("xyz", [10, -30, 5], degrees=True).as_matrix()
    Y = 1000 * X @ R.T + np.array([5.0, -2.0, 30.0])  # metre → mm ölçeği gibi
    s, R2, t = umeyama(X, Y)
    assert s == pytest.approx(1000, rel=1e-9)
    assert np.allclose(R2, R, atol=1e-9)
    assert np.allclose(s * X @ R2.T + t, Y, atol=1e-6)


@pytest.mark.parametrize(("cam_x", "yaw"), [(0.0, 0.0), (-1.0, 45.0), (1.0, -45.0)])
def test_camera_yaw_sign(cam_x, yaw):
    """+X = kişinin solu; kişinin SAĞ tarafındaki (−X) kamera → +45 (right45), bizim kuralla aynı."""
    Rh = Rotation.from_euler("y", 20, degrees=True).as_matrix()  # kafa dünyada döndürülmüş olsun
    eye = np.array([10.0, 1600.0, -50.0])
    C = eye + Rh @ (1000 * np.array([cam_x, 0.0, 1.0]) / np.hypot(cam_x, 1.0))
    look = eye - C
    z = look / np.linalg.norm(look)
    x = np.cross(z, Rh @ np.array([0.0, -1.0, 0.0]))
    x /= np.linalg.norm(x)
    Rc = np.stack([x, np.cross(z, x), z])  # dünya → kamera
    got_yaw, got_pitch = cam_yaw_pitch(Rh, eye, {"R": Rc.tolist(), "t": (-Rc @ C).tolist()})
    assert got_yaw == pytest.approx(yaw, abs=1e-6)
    assert got_pitch == pytest.approx(0.0, abs=1e-6)
