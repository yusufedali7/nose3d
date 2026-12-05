"""nose_refine geri dönüş testleri: profil yoksa / yol kapalıysa landmark fit'i değişmeden döner."""

from pathlib import Path

import numpy as np
import pytest

ASSETS = Path(__file__).resolve().parents[1] / "assets"
pytestmark = pytest.mark.skipif(not any(ASSETS.rglob("flame2023_Open.pkl")), reason="varlıklar yok")


@pytest.fixture(scope="module")
def flame_fit():
    from app.fit import FitResult
    from app.flame_model import load_flame

    fl = load_flame(ASSETS, device="cpu")
    V = fl.v_template.numpy().astype(np.float64)
    return fl, FitResult(vertices=V.copy(), shape=np.zeros(300))


def test_no_profile_view_returns_fit_unchanged(flame_fit):
    from app.nose_refine import refine_nose

    fl, fit = flame_fit
    rep: dict = {}
    images = {"front": np.zeros((64, 64, 3), np.uint8), "right45": None}
    out = refine_nose(fl, fit, images, fl.masks["nose"], report=rep)
    assert np.array_equal(out, fit.vertices)
    assert rep == {"skipped": True, "reason": "no_profile_view"}


def test_unvalidated_profile_returns_fit_unchanged(flame_fit):
    from app.nose_refine import refine_nose

    fl, fit = flame_fit
    rep: dict = {}
    out = refine_nose(fl, fit, {"right90": np.zeros((64, 64, 3), np.uint8)}, fl.masks["nose"], report=rep)
    assert np.array_equal(out, fit.vertices)
    assert rep == {"skipped": True, "reason": "not_validated"}


def test_hard_cap_projection(flame_fit):
    """optimize_band: veri terimi ne isterse istesin ‖δ‖ ≤ 6 mm (izdüşüm, ceza değil)."""
    import torch

    from app.nose_refine import CAP_M, NoseBand, optimize_band

    fl, fit = flame_fit
    band = NoseBand(fl, fit.vertices, fl.masks["nose"])
    V0 = torch.as_tensor(fit.vertices, dtype=torch.float32)
    target = V0 + torch.tensor([0.0, 0.0, 0.05])  # 50 mm öne çek
    V, _ = optimize_band(V0, band, lambda V: 1e4 * (V - target).square().sum(-1).mean(), steps=200, lr=2e-3)
    assert (V - V0).norm(dim=1).max().item() <= CAP_M + 1e-6
    assert (V - V0).norm(dim=1).max().item() > 0.9 * CAP_M
