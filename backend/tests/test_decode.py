"""Fotoğraf çözme: JPG/PNG (OpenCV), iPhone HEIC/HEIF (pillow-heif), EXIF yönü."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.main import decode_image

pillow_heif = pytest.importorskip("pillow_heif")
pillow_heif.register_heif_opener()


def landscape(h=300, w=400) -> Image.Image:
    """Sol yarısı kırmızı, sağ yarısı mavi: döndürme yönü renkten okunur."""
    a = np.zeros((h, w, 3), np.uint8)
    a[:, : w // 2] = (220, 30, 30)
    a[:, w // 2 :] = (30, 30, 220)
    return Image.fromarray(a)


def encode(img: Image.Image, fmt: str, orientation: int | None = None) -> bytes:
    b = io.BytesIO()
    kw = {}
    if orientation is not None:
        ex = Image.Exif()
        ex[0x0112] = orientation
        kw["exif"] = ex.tobytes()
    img.save(b, fmt, quality=95, **kw)
    return b.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "HEIF"])
def test_decode_formats(fmt):
    rgb = decode_image(encode(landscape(), fmt))
    assert rgb is not None and rgb.shape == (300, 400, 3) and rgb.dtype == np.uint8
    assert rgb[150, 50, 0] > 150 and rgb[150, 350, 2] > 150  # renk kanalları RGB sırasında


@pytest.mark.parametrize("fmt", ["JPEG", "HEIF"])
def test_exif_orientation_applied(fmt):
    # Orientation=6: telefon dikey tutuldu → görüntü 90° saat yönünde döndürülerek gösterilir
    rgb = decode_image(encode(landscape(), fmt, orientation=6))
    assert rgb.shape == (400, 300, 3)
    assert rgb[50, 150, 0] > 150 and rgb[350, 150, 2] > 150  # kırmızı üstte, mavi altta


def test_garbage_is_none():
    assert decode_image(b"") is None
    assert decode_image(b"bu bir fotograf degil") is None


def test_check_accepts_heic(monkeypatch):
    monkeypatch.setattr(main.check_mod, "check_images", lambda imgs: [])
    heic = encode(landscape(), "HEIF")
    files = {v: (f"{v}.heic", heic, "image/heic") for v in ("front", "right45", "left45")}
    with TestClient(main.app) as client:
        r = client.post("/check", files=files)
    assert r.status_code == 200
    assert r.json() == {"ok": True, "issues": []}  # "fotoğraf okunamadı" yok
