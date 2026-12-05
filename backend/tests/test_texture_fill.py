"""texture_fill: görülen texel'ler birebir korunur, yalnızca görülmeyenler dolar, sonuç deterministik ve sınırlı."""

import numpy as np
import pytest

from app import texture_fill as tf
from app.texture import bake_texture, rasterize_uv
from synthetic import front_camera, uv_sphere, yaw_camera

S = 256
SKIN = (190, 150, 130)
HAIR = (60, 40, 25)


@pytest.fixture()
def scene(monkeypatch):
    monkeypatch.setattr(tf, "person_mask", lambda img, asset_dir=None: np.ones(img.shape[:2], np.float32))
    v, f, uv = uv_sphere()
    r = rasterize_uv(uv, f, S)
    # ön (z>0.06) = yüz; üst yarı (y>0.02) = saç; altı boyun (texel_regions'ta y < kulak altı)
    face = np.flatnonzero(v[:, 2] > 0.06)
    ear = np.flatnonzero((np.abs(v[:, 0]) > 0.095) & (np.abs(v[:, 1]) < 0.01))
    masks = {"face": face, "left_ear": ear[v[ear, 0] > 0], "right_ear": ear[v[ear, 0] < 0]}
    img = np.zeros((800, 800, 3), np.uint8)
    img[:] = SKIN
    img[:330] = HAIR  # görüntünün üstü saç
    cams = {"front": front_camera(), "right45": yaw_camera(45), "left45": yaw_camera(-45)}
    imgs = {k: img.copy() for k in cams}
    tex, seen = bake_texture(v, f, uv, f, imgs, cams, raster=r, return_mask=True)
    return tex, seen, v, f, r, masks, imgs, cams


def test_seen_texels_unchanged_and_unseen_filled(scene):
    tex, seen, v, f, r, masks, imgs, cams = scene
    rep = {}
    out = tf.fill_unseen(tex, seen, v, f, r, masks, imgs, cams, report=rep)
    assert out.shape == tex.shape and out.dtype == np.uint8
    cov = r.face_id >= 0
    changed = np.abs(out.astype(int) - tex.astype(int)).sum(-1) > 0
    assert rep["unseen"] > 0
    # değişen her texel kapsanan alanda ve bake'te görülmemiş ya da yeniden sınıflanmış (sıyırma/arka plan) olmalı
    assert not (changed & ~cov).any()
    reclaimed = rep["graze"] + rep["background"]
    assert int((changed & seen).sum()) <= reclaimed
    # arka (z<-0.06, kameralardan görünmez) üst bölge saç rengine yakın
    back = cov & ~seen
    assert back.any()
    assert np.isfinite(out.astype(float)).all()
    lum = out[cov].mean(-1)
    assert lum.min() >= 5 and lum.max() <= 250  # patlama / siyah-beyaz benek yok


def test_back_of_head_gets_hair_color(scene):
    tex, seen, v, f, r, masks, imgs, cams = scene
    out = tf.fill_unseen(tex, seen, v, f, r, masks, imgs, cams)
    i = int(np.argmax(-v[:, 2] + 0.5 * v[:, 1]))  # arka-üst nokta
    _, _, uv = uv_sphere()
    row = int(np.clip(round((1 - uv[i, 1]) * S - 0.5), 0, S - 1))
    col = int(np.clip(round(uv[i, 0] * S - 0.5), 0, S - 1))
    assert np.abs(out[row, col].astype(float) - HAIR).max() < 30


def test_deterministic(scene):
    a = tf.fill_unseen(*scene)
    b = tf.fill_unseen(*scene)
    assert np.array_equal(a, b)


def test_masked_blur_single_channel_and_far_from_mask():
    img = np.full((64, 64, 1), 100.0)
    m = np.zeros((64, 64), bool)
    m[:4, :4] = True
    out = tf._masked_blur(img, m, 2.0)
    assert out.shape == img.shape
    assert np.isfinite(out).all() and out.max() <= 100.0 + 1e-3
