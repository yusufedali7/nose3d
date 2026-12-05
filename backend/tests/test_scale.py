import numpy as np
import pytest

from app.scale import INTERPUPILLARY_M, IRIS_A, IRIS_B, apply_scale, estimate_scale, iris_measurements


def synthetic_landmarks(iris_radius_px: float, ipd_px: float, center=(500.0, 400.0)) -> np.ndarray:
    lm = np.zeros((478, 3))
    cx, cy = center
    for idx, ex in ((IRIS_A, cx - ipd_px / 2), (IRIS_B, cx + ipd_px / 2)):
        c, p1, p2, p3, p4 = idx
        lm[c, :2] = (ex, cy)
        lm[p1, :2] = (ex + iris_radius_px, cy)
        lm[p2, :2] = (ex, cy - iris_radius_px)
        lm[p3, :2] = (ex - iris_radius_px, cy)
        lm[p4, :2] = (ex, cy + iris_radius_px)
    return lm


def test_iris_measurements():
    iris_px, ipd_px = iris_measurements(synthetic_landmarks(20, 200))
    assert iris_px == pytest.approx(40)
    assert ipd_px == pytest.approx(200)


def test_scale_from_iris():
    # iris 40 px = 11.7 mm → 200 px IPD = 58.5 mm
    est = estimate_scale(synthetic_landmarks(20, 200), mesh_ipd_m=0.065)
    assert est.source == "iris"
    assert est.target_ipd_m == pytest.approx(0.0585)
    assert est.scale == pytest.approx(0.0585 / 0.065)


def test_scale_falls_back_to_ipd_prior():
    # iris 10 px → IPD 234 mm: makul değil → 63 mm
    est = estimate_scale(synthetic_landmarks(5, 200), mesh_ipd_m=0.06)
    assert est.source == "ipd_prior"
    assert est.target_ipd_m == INTERPUPILLARY_M
    assert est.scale == pytest.approx(0.063 / 0.06)


def test_apply_scale_makes_mm_real():
    v = np.array([[0.0, 0.0, 0.0], [0.065, 0.0, 0.0]])
    est = estimate_scale(synthetic_landmarks(20, 200), mesh_ipd_m=0.065)
    out = apply_scale(v, est.scale)
    assert np.linalg.norm(out[1] - out[0]) == pytest.approx(0.0585)


def test_apply_scale_center():
    v = np.array([[1.0, 1.0, 1.0]])
    assert np.allclose(apply_scale(v, 2.0, center=np.array([1.0, 1.0, 1.0])), v)
