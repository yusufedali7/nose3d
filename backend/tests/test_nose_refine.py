"""nose_refine: sabit kanat önceli (alar_flare), bayrak kapalıyken değişmeden dönüş, 6 mm sınırı, foto kenar ölçümü."""

from pathlib import Path

import numpy as np
import pytest

ASSETS = Path(__file__).resolve().parents[1] / "assets"
needs_flame = pytest.mark.skipif(not any(ASSETS.rglob("flame2023_Open.pkl")), reason="varlıklar yok")


@pytest.fixture(scope="module")
def flame_fit():
    from app.fit import FitResult
    from app.flame_model import load_flame

    fl = load_flame(ASSETS, device="cpu", warmup=False)
    V = fl.v_template.numpy().astype(np.float64)
    return fl, FitResult(vertices=V.copy(), shape=np.zeros(300))


def alar_width(V) -> float:
    from app.nose_regions import load_anchors

    A = load_anchors()["anchors"]
    return float(np.linalg.norm(V[A["alare_l"]] - V[A["alare_r"]]))


@needs_flame
@pytest.mark.parametrize("images, reason", [({"front": np.zeros((64, 64, 3), np.uint8), "right45": None}, "no_profile_view"),
                                            ({"right90": np.zeros((64, 64, 3), np.uint8)}, "not_validated")])
def test_flag_off_returns_fit_unchanged(flame_fit, monkeypatch, images, reason):
    import app.nose_refine as nr

    monkeypatch.setattr(nr, "ALAR_FLARE_MM", 0.0)
    fl, fit = flame_fit
    rep: dict = {}
    out = nr.refine_nose(fl, fit, images, fl.masks["nose"], report=rep)
    assert np.array_equal(out, fit.vertices)
    assert rep == {"skipped": True, "reason": reason}


@needs_flame
def test_default_alar_prior_widens_wings_by_value(flame_fit):
    """Varsayılan açık: alare_l–alare_r +1.0 mm (± 0.1), yalnızca kanat bölgesi oynar, ≤ 0.5 mm/yan, simetrik."""
    import app.nose_refine as nr

    assert nr.ALAR_FLARE_MM == 1.0
    fl, fit = flame_fit
    rep: dict = {}
    out = nr.refine_nose(fl, fit, {"front": None}, fl.masks["nose"], report=rep)  # dets yok → fit ≈ metrik
    assert alar_width(out) - alar_width(fit.vertices) == pytest.approx(0.001, abs=1e-4)
    d = np.linalg.norm(out - fit.vertices, axis=1)
    assert d.max() <= 0.0005 + 1e-9
    from app.nose_regions import load_anchors

    A = load_anchors()["anchors"]
    wings = fit.vertices[[A["alare_l"], A["alare_r"]]]
    moved = fit.vertices[d > 0]
    assert np.linalg.norm(moved[:, None] - wings[None], axis=2).min(1).max() < 0.010  # yalnızca kanatların 10 mm'si
    assert np.abs(out[:, 0] - fit.vertices[:, 0]).sum() == pytest.approx(d.sum(), rel=1e-9)  # yalnızca x yönünde
    assert rep["alar_flare_mm"] == 1.0 and rep["reason"] == "no_profile_view"


@needs_flame
def test_metric_conversion_scales_value(flame_fit):
    """Fit çerçevesi metrikten büyükse (ölçek < 1) aynı gerçek 2 mm daha büyük fit değeri olur."""
    from app.nose_refine import apply_alar_width_prior

    fl, fit = flame_fit
    a = apply_alar_width_prior(fl, fit.vertices, mm_to_fit=1.0)
    b = apply_alar_width_prior(fl, fit.vertices, mm_to_fit=1.25)
    base = alar_width(fit.vertices)
    assert (alar_width(b) - base) / (alar_width(a) - base) == pytest.approx(1.25, rel=1e-3)


@needs_flame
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


def test_photo_alar_edges_snap_to_strongest_edge():
    """Sentetik ön görüntü: açık 'burun' bandı (x 180–320); MP noktaları içeride → kenarlar sınırlara oturur."""
    from app.nose_refine import ALAR_MP, EYE_INNER_MP, photo_alar_ratio

    img = np.full((400, 500, 3), 60, np.uint8)
    img[150:260, 180:320] = 200
    pts = np.zeros((478, 2))
    pts[:, 1] = 220
    pts[list(ALAR_MP), 0] = 250
    pts[ALAR_MP[0], 0], pts[ALAR_MP[-1], 0] = 188, 312  # en dıştakiler, kenardan 8 px içeride
    pts[EYE_INNER_MP[0]] = (200, 100)
    pts[EYE_INNER_MP[1]] = (300, 100)
    r = photo_alar_ratio(img, pts)
    assert abs(r["edge_x"][0] - 179.5) <= 1.5 and abs(r["edge_x"][1] - 319.5) <= 1.5
    assert r["ratio"] == pytest.approx(140 / 100, abs=0.03)
    assert r["mp_ratio"] == pytest.approx(124 / 100)


@needs_flame
def test_deshrink_k1_identical_and_mean_head_fixed(flame_fit):
    import app.nose_refine as nr

    fl, fit = flame_fit
    V = fit.vertices
    assert np.array_equal(nr.deshrink_nose(fl, V, 1.0, 1.0), V)
    M = nr.mean_head(fl)
    assert np.abs(nr.deshrink_nose(fl, M, 2.0, 1.5) - M).max() < 1e-6  # ortalama burun: fark 0 → değişmez


@needs_flame
def test_deshrink_cap_and_band_only(flame_fit):
    import app.nose_refine as nr

    fl, _ = flame_fit
    M = nr.mean_head(fl)
    V = M.copy()
    nose = fl.masks["nose"]
    V[nose, 2] += 0.02  # 20 mm öne: k=2 ile 20 mm ek → 6 mm sınırına takılmalı
    rep: dict = {}
    out = nr.deshrink_nose(fl, V, 2.0, report=rep)
    add = np.linalg.norm(out - V, axis=1)
    assert add.max() <= nr.CAP_M + 1e-9
    assert rep["deshrink_capped"] > 0
    band = nr.NoseBand(fl, V, nose)
    outside = np.setdiff1d(np.arange(len(V)), band.idx)
    assert np.array_equal(out[outside], V[outside])
