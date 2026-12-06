"""dense_fit: ağ olmadan çözücü sınaması (sentetik yoğun sinyal) + kapı/yedek davranışı."""
from pathlib import Path

import numpy as np
import pytest
import torch

from app import dense_fit, fit as fit_mod

ASSETS = Path(__file__).resolve().parent.parent / "assets"
pytestmark = pytest.mark.skipif(not (ASSETS / "flame" / "flame2023_Open.pkl").exists(), reason="FLAME varlıkları yok")


@pytest.fixture(scope="module")
def flame():
    from app.flame_model import load_flame

    return load_flame(ASSETS, "cpu", warmup=False)


def _synth(flame, beta_true, yaws, size=(900, 700), f=1500.0, z=0.7):
    """Gerçek β ile kameralardan mükemmel yoğun sinyal üretir (xy_lv=-8: tam güven)."""
    outs, truth = [], []
    with torch.no_grad():
        V = flame(shape=torch.as_tensor(beta_true, dtype=torch.float32)[None])
        V = (V - flame.eye_midpoint(V)[:, None])[0].numpy()
    for yaw in yaws:
        rvec = fit_mod._rvec_from_euler(yaw, 0.0, 0.0)
        R = fit_mod.FLIP @ fit_mod._rodrigues(torch.as_tensor(rvec, dtype=torch.float32)[None])[0].numpy()
        Xc = V @ R.T + np.array([0.0, 0.0, z])
        xy = np.stack([size[1] / 2 + f * Xc[:, 0] / Xc[:, 2], size[0] / 2 + f * Xc[:, 1] / Xc[:, 2]], 1)
        outs.append({"xy": xy.astype(np.float32), "xy_lv": np.full(5023, -8.0, np.float32), "size": size})
        truth.append(rvec)
    return V, outs


def test_solver_recovers_shape_from_perfect_dense_signal(flame):
    rng = np.random.default_rng(0)
    beta = np.zeros(300)
    beta[:20] = rng.normal(0, 1.2, 20)
    V_true, outs = _synth(flame, beta, (0.0, 40.0, -40.0))
    init = [{"rvec": fit_mod._rvec_from_euler(y + 6, 3, 0), "txy": np.array([0.01, -0.01]), "z": 0.8, "f": 1300.0} for y in (0.0, 40.0, -40.0)]
    V, b, cams, px, _ = dense_fit.solve(flame, outs, init, None, steps=(150, 300))
    mask = flame.masks["nose"]
    err = np.linalg.norm(V[mask] - V_true[mask], axis=1).mean() * 1000
    with torch.no_grad():  # ortalama şekil (β=0) hatası: çözücü bundan belirgin iyi olmalı
        V0 = flame(shape=torch.zeros(1, 300))
        V0 = (V0 - flame.eye_midpoint(V0)[:, None])[0].numpy()
    err0 = np.linalg.norm(V0[mask] - V_true[mask], axis=1).mean() * 1000
    # Mükemmel sinyalde bile ifade serbestliği ve 3 görünümlü perspektif belirsizliği ~3 mm bırakır; çözücü hâlâ ortalama şekilden belirgin iyi olmalı
    assert err < 0.75 * err0 and err < 5.0, f"burun hatası {err:.2f} mm (ortalama şekil {err0:.2f} mm)"
    assert max(px) < 3.0


def test_refit_returns_none_without_assets(flame, monkeypatch):
    monkeypatch.setattr(dense_fit, "ASSET_DIR", Path("/yok/yok"))
    assert dense_fit.available()[0] is False
    assert dense_fit.refit(flame, {}, {}, None) is None
