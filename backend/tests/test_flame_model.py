"""FLAME yükleyici testleri (assets/ yoksa atlanır)."""

from pathlib import Path

import numpy as np
import pytest
import torch

ASSETS = Path(__file__).resolve().parents[1] / "assets"
pytestmark = pytest.mark.skipif(not any(ASSETS.rglob("flame2023_Open.pkl")), reason="FLAME varlıkları yok")


@pytest.fixture(scope="module")
def flame():
    from app.flame_model import load_flame

    return load_flame(ASSETS, device="cpu")


def test_zero_params_equal_template(flame):
    v = flame()
    assert v.shape == (1, 5023, 3)
    assert torch.allclose(v[0], flame.v_template, atol=1e-6)


def test_axes_convention(flame):
    v = flame.v_template
    nose = v[flame.masks["nose"]].mean(0)
    assert nose[2] > 0.03  # burun +Z (öne)
    assert v[flame.masks["left_eyeball"]].mean(0)[0] > 0  # +X = kişinin solu
    assert v[flame.masks["scalp"]].mean(0)[1] > nose[1]  # Y yukarı


def test_shape_and_jaw_change_mesh(flame):
    shape = torch.zeros(2, 300)
    shape[1, 0] = 2.0
    pose = torch.zeros(2, 5, 3)
    pose[1, 2, 0] = 0.3  # çene açık
    v = flame(shape=shape, pose=pose)
    assert v.shape == (2, 5023, 3)
    lips = flame.masks["lips"]
    assert (v[1, lips] - v[0, lips]).norm(dim=-1).max() > 0.005


def test_landmarks_on_surface(flame):
    lm = flame.landmarks(flame()).detach()
    assert lm.shape == (1, 105, 3)
    assert len(flame.mp_landmark_indices) == 105
    assert lm[0, :, 2].max() < flame.v_template[:, 2].max() + 1e-6


def test_split_uv_seams_keeps_flame_order():
    from app.flame_model import load_uv_template, split_uv_seams, load_flame

    vt, ft = load_uv_template(ASSETS)
    faces = load_flame(ASSETS, device="cpu").faces
    src, uv_idx, out = split_uv_seams(faces, ft)
    assert (src[:5023] == np.arange(5023)).all()
    assert (src[out] == faces).all() and (uv_idx[out] == ft).all()
