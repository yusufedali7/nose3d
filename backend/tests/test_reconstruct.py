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
    """A'nın a-fitting API'sini taklit eden sahtelerle gerçek yol: Landmarks.detect → fit_detections → doku → export."""
    v, f, uv = uv_sphere()
    left_eye, right_eye = 100, 120  # küre vertex'leri göz küresi "maskesi" olarak
    mesh_ipd = float(np.linalg.norm(v[left_eye] - v[right_eye]))
    flame = SimpleNamespace(
        faces=f, masks={"left_eyeball": [left_eye], "right_eyeball": [right_eye], "nose": [0, 1]}, mp_landmark_indices=None
    )

    lm = np.zeros((478, 2))
    for idx, ex in ((IRIS_A, 300.0), (IRIS_B, 500.0)):  # iris 40 px, IPD 200 px → 58.5 mm
        c, p1, p2, p3, p4 = idx
        lm[[c, p1, p2, p3, p4]] = [(ex, 400), (ex + 20, 400), (ex, 380), (ex - 20, 400), (ex, 420)]

    class FakeLandmarks:  # landmarks.Landmarks gibi
        def detect(self, image):
            return SimpleNamespace(image_size=image.shape[:2], points478=lm, yaw=0.0, pitch=0.0, roll=0.0)

    main.app.state.models.update(
        landmarks=FakeLandmarks(), flame=flame, uv=(uv, f), uv_raster=rasterize_uv(uv, f, main.TEXTURE_SIZE)
    )
    main.app.state.startup_warnings = []
    monkeypatch.setattr(main.check_mod, "check_images", lambda imgs: [])

    calls = {}

    def fake_fit_detections(fl, dets, debug_dir=None, images=None):  # fit.fit_detections gibi
        calls.update(flame=fl, views=sorted(dets), images=sorted(images or {}))
        return SimpleNamespace(vertices=v, cameras={"front": front_camera()}, steps_ms={}, px_error={})

    monkeypatch.setattr(main.fit_mod, "fit_detections", fake_fit_detections, raising=False)
    monkeypatch.setattr(main.dense_fit, "ENABLED", False)  # sahte FLAME/fit: yoğun fit uygulanamaz (yedek uyarısı bu testin konusu değil)
    # nose_refine / nose_regions hazır değilse STUB olur, hazırsa çalışır; ikisinde de çökme ve HATA yok

    r = client.post("/reconstruct", files=files(jpg(gradient_image())))
    assert r.status_code == 200, r.text
    body = r.json()
    w = " | ".join(body["warnings"])
    assert "fit" not in w and "doku" not in w and "HATA" not in w and "ölçek" not in w, w
    assert calls["flame"] is flame and calls["views"] == sorted(REQUIRED) and calls["images"] == sorted(REQUIRED)

    out = main.OUTPUTS_DIR / body["model_id"]
    mesh = trimesh.load(out / "head.glb", process=False, force="mesh")
    expected = v * (0.0585 / mesh_ipd)  # metrik ölçek yalnızca export'ta uygulandı
    assert np.allclose(mesh.vertices[: len(v)], expected, atol=1e-6)
    assert (out / "obj" / "head.obj").exists()
    assert set(body["steps_ms"]) == set(main.STEP_NAMES)  # debug görseli steps_ms'i değiştirmez
    dbg = cv2.imread(str(out / "debug" / "front_mesh.png"))
    assert dbg is not None and dbg.shape[:2] == (800, 800)
    assert (dbg[..., 1].astype(int) - dbg[..., 2]).max() > 60  # yeşil tel kafes çizildi
    tex = np.asarray(mesh.visual.material.baseColorTexture)
    assert tex.shape[:2] == (main.TEXTURE_SIZE, main.TEXTURE_SIZE)
    # OpenCV kamerasıyla fotoğraftan gerçekten renk alındı (yanlış kuralda ptp = 0, düz ten rengi)
    assert np.ptp(tex[..., 0]) > 60 and np.ptp(tex[..., 1]) > 60
