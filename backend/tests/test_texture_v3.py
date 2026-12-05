"""texture v3: fotoğrafların görmediği bölgeler — silüet payı, güven karışımı, kıyafet reddi, saç/cilt dolgusu.

Her test aynı sahneyi v2 (V2 ayarları) ve v3 (varsayılan) ile pişirir: v2'de kusur görünür, v3'te kaybolur.
Sahne: kameraya bakan küre (r = 0.1, 0.5 m), tek ön fotoğraf; fotoğrafın bir kısmı kasıtlı olarak "yanlış"
(duvar, tişört, saç).
"""

import numpy as np
import pytest

from app.texture import bake_texture, project_points, rasterize_uv, vertex_normals
from synthetic import front_camera, uv_sphere

S = 512
SKIN = np.array([200, 160, 140])
HAIR = np.array([40, 30, 25])
NAVY = np.array([30, 40, 90])
V2 = dict(fill="blur", min_confidence=0, silhouette_margin=0)  # NOSE3D_TEXTURE_V3=0 ile aynı


@pytest.fixture(scope="module")
def scene():
    v, f, uv = uv_sphere()
    return v, f, uv, rasterize_uv(uv, f, S), front_camera()


def texel_colors(tex, uv, idx):
    rows = np.clip(np.rint((1 - uv[idx, 1]) * S - 0.5), 0, S - 1).astype(int)
    cols = np.clip(np.rint(uv[idx, 0] * S - 0.5), 0, S - 1).astype(int)
    return tex[rows, cols].astype(float)


def dev(tex, uv, idx, ref):
    return np.abs(texel_colors(tex, uv, idx) - ref).max(axis=1)


def photo(fill=SKIN):
    return np.broadcast_to(np.asarray(fill, np.uint8), (800, 800, 3)).copy()


def test_silhouette_background_does_not_leak(scene):
    """Mesh gerçek kafadan 5 px büyük: silüet kenarındaki texel'ler duvarı (beyaz) örnekler (görüntü 2-3)."""
    v, f, uv, r, cam = scene
    ys, xs = np.mgrid[0:800, 0:800]
    img = photo()
    img[np.hypot(xs - 400, ys - 400) >= 158] = 250  # küre silüeti ≈ 163 px
    xy, _ = project_points(v, cam)
    ring = np.flatnonzero((np.hypot(xy[:, 0] - 400, xy[:, 1] - 400) > 158) & (vertex_normals(v, f)[:, 2] > 0))
    old = dev(bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, **V2), uv, ring, SKIN)
    new = dev(bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r), uv, ring, SKIN)
    assert old.mean() > 70  # v2: kenar halkası duvar rengi
    assert new.mean() < 0.4 * old.mean() and new.max() < 70


def test_neck_rejects_clothing(scene):
    """Fotoğrafın alt kısmı lacivert tişört; boyun bölgesi tişörtü değil cilt rengini almalı (görüntü 1)."""
    v, f, uv, r, cam = scene
    img = photo()
    img[520:] = NAVY
    neck = np.flatnonzero(v[:, 1] < -0.06)
    regions = {"neck": neck, "face": np.flatnonzero(v[:, 1] > -0.02)}
    front_neck = neck[v[neck, 2] > 0.03]
    old = dev(bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, **V2), uv, front_neck, SKIN)
    dbg: dict = {}
    new = dev(bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, regions=regions, debug=dbg),
              uv, front_neck, SKIN)
    assert old.mean() > 100
    assert new.mean() < 10 and np.median(new) <= 3
    assert dbg["rejected"] > 0
    assert np.abs(dbg["skin_rgb"] - SKIN).max() < 3


def test_shaded_skin_is_not_rejected(scene):
    """Gölgedeki boyun (aynı ton, %30 koyu) cilt sayılır, reddedilmez."""
    v, f, uv, r, cam = scene
    img = photo()
    shade = np.rint(SKIN * 0.7)
    img[520:] = shade
    neck = np.flatnonzero(v[:, 1] < -0.06)
    dbg: dict = {}
    tex = bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, debug=dbg,
                       regions={"neck": neck, "face": np.flatnonzero(v[:, 1] > -0.02)})
    deep = neck[(v[neck, 2] > 0.05) & (v[neck, 1] < -0.07)]
    assert np.median(dev(tex, uv, deep, shade)) <= 3


def test_unseen_scalp_gets_hair_and_back_gets_skin(scene):
    """Fotoğrafın üstü koyu saç; görülmeyen kafa arkası saç, ense cilt olmalı (görüntü 2-3: kel ense, keskin sınır)."""
    v, f, uv, r, cam = scene
    img = photo()
    img[:330] = HAIR
    scalp = np.flatnonzero(v[:, 1] > 0.04)
    regions = {"scalp": scalp, "face": np.flatnonzero(v[:, 1] <= 0.04)}
    back_scalp = np.flatnonzero((v[:, 1] > 0.075) & (v[:, 2] < -0.03))
    back_skin = np.flatnonzero((v[:, 1] < -0.03) & (v[:, 2] < -0.07))
    old = bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, **V2)
    dbg: dict = {}
    new = bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, regions=regions, debug=dbg)
    assert dev(old, uv, back_scalp, HAIR).mean() > 80  # v2: tek ortalama renk (ne saç ne cilt)
    assert dev(new, uv, back_scalp, HAIR).mean() < 25
    assert dev(old, uv, back_skin, SKIN).mean() > 40
    assert dev(new, uv, back_skin, SKIN).mean() < 10
    assert np.abs(dbg["hair_rgb"] - HAIR).max() < 3


def test_bald_scalp_falls_back_to_skin(scene):
    """Kafa üstünde koyu texel yoksa (kel/açık saç) saç rengi uydurulmaz, cilt ile doldurulur."""
    v, f, uv, r, cam = scene
    scalp = np.flatnonzero(v[:, 1] > 0.04)
    dbg: dict = {}
    tex = bake_texture(v, f, uv, f, {"front": photo()}, {"front": cam}, raster=r, debug=dbg,
                       regions={"scalp": scalp, "face": np.flatnonzero(v[:, 1] <= 0.04)})
    assert dbg["hair_rgb"] is None
    back_scalp = np.flatnonzero((v[:, 1] > 0.075) & (v[:, 2] < -0.03))
    assert dev(tex, uv, back_scalp, SKIN).max() <= 3


def test_confidence_map_and_seen_texels_unchanged(scene):
    """Dik görülen texel'ler %100 fotoğraf (güven 1); arka yarı güven 0. Fotoğraf rengi v2 ile aynı kalır."""
    v, f, uv, r, cam = scene
    ys, xs = np.mgrid[0:800, 0:800]
    img = np.stack([xs * 255 / 799, ys * 255 / 799, np.full_like(xs, 128.0)], -1).astype(np.uint8)
    dbg: dict = {}
    new = bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, debug=dbg)
    old = bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=r, **V2)
    conf = dbg["confidence"]
    assert conf.shape == (S, S) and conf.min() >= 0 and conf.max() <= 1
    facing = np.flatnonzero(vertex_normals(v, f)[:, 2] > 0.6)
    assert (dev(new, uv, facing, texel_colors(old, uv, facing)) <= 1).all()
    back = np.flatnonzero(v[:, 2] < -0.05)
    rows = np.clip(np.rint((1 - uv[back, 1]) * S - 0.5), 0, S - 1).astype(int)
    cols = np.clip(np.rint(uv[back, 0] * S - 0.5), 0, S - 1).astype(int)
    assert conf[rows, cols].max() == 0
