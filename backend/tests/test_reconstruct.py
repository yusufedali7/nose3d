"""/check ve /reconstruct: A modülleri yokken STUB yolu, varmış gibi (sahte FLAME = küre) gerçek yol."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

import app.main as main
from app.scale import IRIS_A, IRIS_B
from app.texture import rasterize_uv
from synthetic import front_camera, gradient_image, uv_sphere

REQUIRED = ("front", "right45", "left45")


def jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def files(data: bytes):
    return {v: (f"{v}.jpg", data, "image/jpeg") for v in REQUIRED}


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


def test_check_missing_field_422(client):
    r = client.post("/check", files={"front": ("front.jpg", b"x", "image/jpeg")})
    assert r.status_code == 422


def test_check_unreadable_image(client):
    r = client.post("/check", files=files(b"not an image"))
    body = r.json()
    assert r.status_code == 200 and body["ok"] is False
    assert {i["view"] for i in body["issues"]} == set(REQUIRED)


def test_reconstruct_stub_does_not_crash(client):
    r = client.post("/reconstruct", files=files(jpg(gradient_image())))
    assert r.status_code == 200
    body = r.json()
    assert set(body["steps_ms"]) == set(main.STEP_NAMES)
    assert any(w.startswith("STUB") for w in body["warnings"])
    assert client.get(body["glb_url"]).content[:4] == b"glTF"
    assert client.get(body["nose_regions_url"]).json()["vertex_count"] == 5023


def test_reconstruct_real_path_with_fake_flame(client, monkeypatch):
    v, f, uv = uv_sphere()
    flame = SimpleNamespace(faces=f, nose_mask=None)
    main.app.state.models.update(
        landmarker=object(), flame=flame, uv=(uv, f), uv_raster=rasterize_uv(uv, f, main.TEXTURE_SIZE)
    )
    main.app.state.startup_warnings = []

    lm = np.zeros((478, 3))
    for idx, ex in ((IRIS_A, 300.0), (IRIS_B, 500.0)):  # iris 40 px, IPD 200 px → 58.5 mm
        c, p1, p2, p3, p4 = idx
        lm[[c, p1, p2, p3, p4], :2] = [(ex, 400), (ex + 20, 400), (ex, 380), (ex - 20, 400), (ex, 420)]

    monkeypatch.setattr(main.landmarks_mod, "detect_landmarks", lambda lmk, img: lm)
    monkeypatch.setattr(main.check_mod, "check_images", lambda imgs: [])
    eyes = np.array([[-0.0325, 0.0, 0.09], [0.0325, 0.0, 0.09]])  # mesh IPD 65 mm
    fake_fit = SimpleNamespace(vertices=v, cameras={"front": front_camera()}, eye_centers=eyes)
    monkeypatch.setattr(main.fit_mod, "fit_multiview", lambda fl, lms, sizes: fake_fit)
    # nose_refine ve nose_regions hâlâ NotImplementedError → STUB uyarısı, çökme yok

    r = client.post("/reconstruct", files=files(jpg(gradient_image())))
    assert r.status_code == 200, r.text
    body = r.json()
    w = " | ".join(body["warnings"])
    assert "fit" not in w and "doku" not in w and "HATA" not in w
    assert "STUB: nose_refine.refine_nose" in w and "STUB: nose_regions.build_nose_regions" in w

    out = main.OUTPUTS_DIR / body["model_id"]
    mesh = trimesh.load(out / "head.glb", process=False, force="mesh")
    expected = v * (0.0585 / 0.065)  # metrik ölçek uygulandı
    assert np.allclose(mesh.vertices[: len(v)], expected, atol=1e-6)
    assert (out / "obj" / "head.obj").exists()
    tex = np.asarray(mesh.visual.material.baseColorTexture)
    assert tex.shape[:2] == (main.TEXTURE_SIZE, main.TEXTURE_SIZE)
