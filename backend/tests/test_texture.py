import numpy as np

from app.texture import bake_texture, project_points, rasterize_uv, vertex_normals
from synthetic import Cam, front_camera, gradient_image, uv_sphere


def test_sphere_outward_normals():
    v, f, _ = uv_sphere()
    n = vertex_normals(v, f)
    assert (np.einsum("ij,ij->i", n, v) > 0).mean() > 0.99


def test_front_point_projects_to_center():
    cam = front_camera()
    xy, depth = project_points(np.array([[0.0, 0.0, 0.1], [0.0, 0.05, 0.0]]), cam)
    assert np.allclose(xy[0], [400, 400])
    assert depth[0] > 0
    assert xy[1, 1] < 400  # +Y yukarı → görüntüde yukarı


def test_projection_matches_fit_camera_convention():
    """fit.Camera.project (A, OpenCV) formülüyle birebir: X_cv = R·X + t, u = W/2 + f·x/z, v = H/2 + f·y/z."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(0)
    for yaw in (0, 45, -45, 90):
        R = np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        cam = Cam(R=R, t=np.array([0.01, -0.02, 0.6]), focal=1234.0, image_size=(1000, 750))
        X = rng.uniform(-0.1, 0.1, (50, 3))
        Xc = X @ R.T + cam.t
        ref = np.stack([750 / 2 + cam.focal * Xc[:, 0] / Xc[:, 2], 1000 / 2 + cam.focal * Xc[:, 1] / Xc[:, 2]], 1)
        xy, depth = project_points(X, cam)
        assert np.allclose(xy, ref) and np.allclose(depth, Xc[:, 2]) and (depth > 0).all()


def test_bake_front_matches_photo():
    v, f, uv = uv_sphere()
    cam = front_camera()
    img = gradient_image()
    S = 1024
    raster = rasterize_uv(uv, f, S)
    tex, mask = bake_texture(v, f, uv, f, {"front": img}, {"front": cam}, raster=raster, return_mask=True)
    assert tex.shape == (S, S, 3) and tex.dtype == np.uint8

    # Kameraya bakan vertex'lerin UV texel rengi, fotoğraftaki izdüşüm rengine eşit olmalı
    n = vertex_normals(v, f)
    xy, _ = project_points(v, cam)
    facing = (n @ np.array([0, 0, 1.0])) > 0.5
    assert facing.sum() > 100 and (v[facing, 2] > 0).all()  # gerçekten ön yarı
    cols = np.clip(np.rint(uv[facing, 0] * S - 0.5), 0, S - 1).astype(int)
    rows = np.clip(np.rint((1 - uv[facing, 1]) * S - 0.5), 0, S - 1).astype(int)
    expected = img[np.rint(xy[facing, 1]).astype(int), np.rint(xy[facing, 0]).astype(int)].astype(float)
    got = tex[rows, cols].astype(float)
    assert np.abs(got - expected).max() < 6

    # Arka yarı görünmez → maske dışı ama doldurulmuş (siyah delik yok)
    assert 0.3 < mask[raster.face_id >= 0].mean() < 0.7
    assert tex[~mask].min() > 0
