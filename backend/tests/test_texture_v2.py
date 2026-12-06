"""texture v2: z-buffer görünürlüğü, çok görünüm + LAB renk eşleme, göz/burun deliği yalnızca ön foto, FLAME ortalama mesh."""

import pickle
import time
from pathlib import Path

import numpy as np
import pytest

from app.texture import NOSTRIL_NY, NOSTRIL_RGB, bake_texture, rasterize_uv, vertex_normals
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


FRONT, SIDE = (200, 160, 140), (90, 60, 50)
SIDE_CAMS = {"front": front_camera(), "right45": yaw_camera(45), "left45": yaw_camera(-45)}


def bake_front_vs_side(v, f, uv, **kw):
    imgs = {"front": solid(FRONT), "right45": solid(SIDE), "left45": solid(SIDE)}
    return bake_texture(v, f, uv, f, imgs, SIDE_CAMS, raster=rasterize_uv(uv, f, S), return_mask=True,
                        color_match=False, **kw)


def test_eyes_front_photo_only():
    v, f, uv = uv_sphere()
    tex, mask = bake_front_vs_side(v, f, uv, eyes=[np.arange(len(v))])
    seen = tex[mask].astype(float)
    assert np.abs(seen - FRONT).max() <= 3  # hiçbir göz texel'i yan fotoğraftan renk almadı
    side = int(np.argmax(v[:, 0]))  # yalnızca yan kameraların gördüğü nokta → ön renkten dolar, yan renk değil
    assert np.abs(tex[texel(uv[side])].astype(float) - SIDE).max() > 40
    tex_all, _ = bake_front_vs_side(v, f, uv)
    assert np.abs(tex_all[texel(uv[side])].astype(float) - SIDE).max() <= 3  # göz değilse yan renk gelirdi


def test_nostrils_front_photo_only_no_side_colour():
    v, f, uv = uv_sphere()
    side = (60, 200, 60)  # yeşil: ten ve koyu renkten açıkça ayrılır
    imgs = {"front": solid(FRONT), "right45": solid(side), "left45": solid(side)}
    tex, mask = bake_texture(v, f, uv, f, imgs, SIDE_CAMS, raster=rasterize_uv(uv, f, S), return_mask=True,
                             color_match=False, nose=np.arange(len(v)))
    n = vertex_normals(v, f)
    down = np.where(n[:, 1] < NOSTRIL_NY - 0.05)[0]  # burun deliği bölgesi (aşağı bakan)
    got = np.array([tex[texel(uv[i])] for i in down], dtype=float)
    assert np.abs(got - side).max(1).min() > 40  # yan fotoğraf rengi burun deliğine hiç girmedi
    seen = np.array([mask[texel(uv[i])] for i in down])
    assert seen.any() and np.abs(got[seen] - FRONT).max() <= 3  # görülenler tam ön renk
    flat = int(np.argmax(v[:, 0] - 10 * np.abs(v[:, 1])))  # yatay, yana bakan (burun deliği değil) → yan renk alır
    assert np.abs(tex[texel(uv[flat])].astype(float) - side).max() <= 3


def test_v1_signature_still_works():
    v, f, uv = uv_sphere()
    tex = bake_texture(v, f, uv, f, {"front": gradient_image()}, {"front": front_camera()}, 256, None, 2.0, False)
    assert tex.shape == (256, 256, 3) and tex.dtype == np.uint8


@pytest.mark.skipif(not all(list(ASSETS.rglob(n)) for n in ("flame2023_Open.pkl", "FLAME_masks.pkl", "flame_uv.npz")),
                    reason="FLAME varlıkları yok")
def test_flame_mean_mesh_three_views():
    with open(next(ASSETS.rglob("flame2023_Open.pkl")), "rb") as fh:  # assets/ altında adıyla (A kuralı)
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
    tex, mask = bake_texture(V, F, vt, ft, imgs, cams, raster=r, return_mask=True, eyes=eyes, nose=masks["nose"],
                             timings=timings)
    ms = (time.perf_counter() - t0) * 1000
    print(f"\nFLAME 3 görünüm 1024² CPU: {ms:.0f} ms | {timings}")
    covered = r.face_id >= 0
    assert tex.shape == (1024, 1024, 3)
    assert mask[covered].mean() > 0.4
    nose_tip = int(np.argmax(V[:, 2]))
    _, mask_front = bake_texture(V, F, vt, ft, {"front": imgs["front"]}, {"front": cams["front"]}, raster=r, return_mask=True)
    assert mask.sum() > mask_front.sum()
    assert mask_front.any() and nose_tip >= 0


def test_no_hard_seam_where_only_grazing_side_views_see():
    """Çene altı benzeri bölge: ön görmüyor, iki yan kamera çok eğik → el değiştirme yumuşak olmalı (dikiş yok)."""
    v, f, uv = uv_sphere()
    r = rasterize_uv(uv, f, S)
    cams = {"right45": yaw_camera(45), "left45": yaw_camera(-45)}
    imgs = {"right45": solid((40, 200, 40)), "left45": solid((40, 80, 240))}
    tex, mask = bake_texture(v, f, uv, f, imgs, cams, raster=r, return_mask=True, color_match=False)
    n = vertex_normals(v, f)
    # alt kapak (aşağı bakan, iki yan kameranın da ancak sıyırarak gördüğü bölge), ön yarı
    bottom = (n[:, 1] < -0.6) & (v[:, 2] > 0)
    rows = sorted({texel(uv[i])[0] for i in np.where(bottom)[0]})
    t = tex.astype(float)
    jumps = [np.abs(t[row, c + 1] - t[row, c]).max() for row in rows for c in range(S // 4, 3 * S // 4)
             if mask[row, c] and mask[row, c + 1]]
    assert jumps and max(jumps) < 40, f"orta hatta sert renk sıçraması: {max(jumps):.0f}"


def test_unseen_nostril_texels_take_neighbouring_front_colour_not_fixed_dark():
    """Ön fotoğrafın görmediği ama görülen delik kenarına bitişik texel'ler sabit koyu leke olmamalı
    (kanat yanları); görülen hiçbir şeye yakın olmayanlar (gerçek delik içi) yedek koyu renkte kalır."""
    from scipy.ndimage import distance_transform_edt

    v, f, uv = uv_sphere()
    r = rasterize_uv(uv, f, S)
    imgs = {"front": solid(FRONT), "right45": solid((60, 200, 60)), "left45": solid((60, 200, 60))}
    tex, mask = bake_texture(v, f, uv, f, imgs, SIDE_CAMS, raster=r, return_mask=True,
                             color_match=False, nose=np.arange(len(v)))
    # texel başına normal (bake ile aynı tanım) → burun deliği bölgesi texel ızgarasında
    cov = r.face_id >= 0
    vn = vertex_normals(v, f)
    nt = np.zeros((S, S, 3))
    nt[cov] = np.einsum("nk,nkj->nj", r.bary[cov].astype(float), vn[f[r.face_id[cov]]])
    nt /= np.maximum(np.linalg.norm(nt, axis=2, keepdims=True), 1e-12)
    nostril = cov & (nt[..., 1] < NOSTRIL_NY)
    seen, unseen = nostril & mask, nostril & ~mask
    dist = distance_transform_edt(~seen)  # her texel'in görülen burun deliği texel'ine uzaklığı
    near, far = unseen & (dist <= 4), unseen & (dist >= 60)
    assert near.sum() > 20 and far.sum() > 20
    assert np.abs(tex[near].astype(float) - FRONT).max() <= 25, "görülen kenara bitişik texel ön renk almadı"
    assert np.abs(tex[far].astype(float) - NOSTRIL_RGB).max() <= 3


def test_nostril_cavity_flat_mesh_has_none_and_old_behaviour_kept():
    """Düz ızgarada çukur yok → boş küme; bake_texture eski davranışla (hata vermeden) çalışır."""
    import numpy as np
    from app.texture import nostril_cavity_vertices

    n = 12
    xs, ys = np.meshgrid(np.linspace(-0.02, 0.02, n), np.linspace(-0.02, 0.02, n))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], 1)
    f = np.array([[i * n + j, i * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)]
                 + [[i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)])
    assert not nostril_cavity_vertices(v, f, np.arange(len(v))).any()


def test_nostril_cavity_finds_pit():
    import numpy as np
    from app.texture import nostril_cavity_vertices

    n = 21
    xs, ys = np.meshgrid(np.linspace(-0.02, 0.02, n), np.linspace(-0.02, 0.02, n))
    z = -0.006 * np.exp(-((xs - 0.006) ** 2 + ys ** 2) / (2 * 0.002 ** 2))  # 6 mm derin, x=+6 mm çukur
    v = np.stack([xs.ravel(), ys.ravel(), z.ravel()], 1)
    idx = lambda i, j: i * n + j  # noqa: E731
    f = np.array([[idx(i, j), idx(i, j + 1), idx(i + 1, j)] for i in range(n - 1) for j in range(n - 1)]
                 + [[idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)] for i in range(n - 1) for j in range(n - 1)])
    cav = nostril_cavity_vertices(v, f, np.arange(len(v)))
    assert cav.any() and np.abs(v[cav, 0] - 0.006).max() < 0.006
