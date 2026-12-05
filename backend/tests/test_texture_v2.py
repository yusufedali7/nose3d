"""texture v2: z-buffer görünürlüğü, çok görünüm + LAB renk eşleme, göz diski, FLAME ortalama mesh."""

import pickle
import time
from pathlib import Path

import numpy as np
import pytest

from app.texture import EYE_PUPIL, EYE_SCLERA, bake_texture, rasterize_uv
from synthetic import front_camera, gradient_image, two_spheres, uv_sphere, yaw_camera

S = 512
ASSETS = Path(__file__).resolve().parents[1] / "assets"


def texel(uv_pt, size=S):
    return int(np.clip(round((1 - uv_pt[1]) * size - 0.5), 0, size - 1)), int(np.clip(round(uv_pt[0] * size - 0.5), 0, size - 1))


def solid(rgb, size=(800, 800)):
    return np.broadcast_to(np.array(rgb, np.uint8), (*size, 3)).copy()


def test_zbuffer_hides_occluded_surface():
    v, f, uv, n_big = two_spheres()
    r = rasterize_uv(uv, f, S)
    front_big = int(np.argmax(v[:n_big, 2]))  # büyük kürenin en ön noktası: küçük kürenin arkasında
    # küçük küre kameradan 0.3 m'de, açısal yarıçapı 0.04/0.3 ≈ 0.13 rad; y > 0.075'teki ön noktalar açıkta
    big = np.arange(n_big)
    upper = int(big[v[:n_big, 1] > 0.075][np.argmax(v[:n_big][v[:n_big, 1] > 0.075, 2])])
    _, mask = bake_texture(v, f, uv, f, {"front": gradient_image()}, {"front": front_camera()}, raster=r, return_mask=True)
    assert not mask[texel(uv[front_big])], "örtülen nokta fotoğraftan renk almamalı"
    assert mask[texel(uv[upper])]
    _, mask_v1 = bake_texture(v, f, uv, f, {"front": gradient_image()}, {"front": front_camera()}, raster=r, return_mask=True, zbuffer_tol=10.0)
    assert mask_v1[texel(uv[front_big])]  # z-buffer kapalıyken (v1 davranışı) yanlışlıkla görünür sayılırdı


def test_multiview_coverage_and_lab_color_match():
    v, f, uv = uv_sphere()
    r = rasterize_uv(uv, f, S)
    cams = {"front": front_camera(), "right45": yaw_camera(45), "left45": yaw_camera(-45)}
    imgs = {"front": solid((180, 140, 120)), "right45": solid((120, 90, 75)), "left45": solid((230, 190, 170))}
    t1, m1 = bake_texture(v, f, uv, f, {"front": imgs["front"]}, {"front": cams["front"]}, raster=r, return_mask=True)
    t3, m3 = bake_texture(v, f, uv, f, imgs, cams, raster=r, return_mask=True)
    assert m3.sum() > 1.3 * m1.sum()  # ±45 görünümleri kapsamayı artırır
    seen = t3[m3].astype(float)
    assert np.abs(seen - [180, 140, 120]).max() <= 4  # yan görünümler ön renge eşlendi, dikiş yok
    raw = bake_texture(v, f, uv, f, imgs, cams, raster=r, color_match=False)
    assert np.abs(raw[m3].astype(float) - [180, 140, 120]).max() > 30  # eşleme olmasa renk sıçrardı


def test_eye_disc():
    v, f, uv = uv_sphere(0.012)  # göz küresi boyutunda
    r = rasterize_uv(uv, f, S)
    tex = bake_texture(v, f, uv, f, {"front": solid((200, 160, 140))}, {"front": front_camera(0.3)}, raster=r,
                       eyes=[np.arange(len(v))])
    front = int(np.argmax(v[:, 2]))
    side = int(np.argmax(v[:, 0]))
    assert np.abs(tex[texel(uv[front])].astype(float) - EYE_PUPIL).max() < 10
    assert np.abs(tex[texel(uv[side])].astype(float) - EYE_SCLERA).max() < 10


def test_v1_signature_still_works():
    v, f, uv = uv_sphere()
    tex = bake_texture(v, f, uv, f, {"front": gradient_image()}, {"front": front_camera()}, 256, None, 2.0, False)
    assert tex.shape == (256, 256, 3) and tex.dtype == np.uint8


@pytest.mark.skipif(not (ASSETS / "flame" / "flame2023_Open.pkl").exists() or not list(ASSETS.rglob("flame_uv.npz")),
                    reason="FLAME varlıkları yok")
def test_flame_mean_mesh_three_views():
    with open(ASSETS / "flame" / "flame2023_Open.pkl", "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    with open(next(ASSETS.rglob("FLAME_masks.pkl")), "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    z = np.load(next(ASSETS.rglob("flame_uv.npz")))
    V, F, vt, ft = np.asarray(d["v_template"], float), np.asarray(d["f"], int), z["vt"], z["ft"]
    eyes = [masks["left_eyeball"], masks["right_eyeball"]]
    V = V - V[np.concatenate(eyes)].mean(0)  # orijin gözlerin ortası
    r = rasterize_uv(vt, ft, 1024)
    cams = {"front": front_camera(0.6, 1500, (1024, 768)), "right45": yaw_camera(45, 0.6, 1500, (1024, 768)),
            "left45": yaw_camera(-45, 0.6, 1500, (1024, 768))}
    imgs = {k: gradient_image((1024, 768)) for k in cams}
    timings: dict = {}
    t0 = time.perf_counter()
    tex, mask = bake_texture(V, F, vt, ft, imgs, cams, raster=r, return_mask=True, eyes=eyes, timings=timings)
    ms = (time.perf_counter() - t0) * 1000
    print(f"\nFLAME 3 görünüm 1024² CPU: {ms:.0f} ms | {timings}")
    covered = r.face_id >= 0
    assert tex.shape == (1024, 1024, 3)
    assert mask[covered].mean() > 0.4
    nose_tip = int(np.argmax(V[:, 2]))
    _, mask_front = bake_texture(V, F, vt, ft, {"front": imgs["front"]}, {"front": cams["front"]}, raster=r, return_mask=True)
    assert mask.sum() > mask_front.sum()
    assert mask_front.any() and nose_tip >= 0
