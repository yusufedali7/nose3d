"""Video bonusu: video_frames çıkarımı (bozuk/kısa video → boş + neden), /reconstruct'ta video yokken sonuç
fotoğraflarla aynı, bozuk video → Türkçe uyarı, çökme yok."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

import app.fit as fit_mod
import app.main as main
from app.video_frames import extract_views, is_video_view

BACKEND = Path(__file__).resolve().parents[1]
P01 = BACKEND.parent / "data" / "dev" / "p01"
needs_p01 = pytest.mark.skipif(not (P01 / "front.jpeg").exists() or not any((BACKEND / "assets").rglob("flame2023_Open.pkl")),
                               reason="data/dev/p01 veya varlıklar yok")


class NoFace:
    def detect(self, rgb):
        return None


def write_video(path: Path, n: int, size=(160, 120)) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 40 + i, np.uint8))
    w.release()
    return path


def test_garbage_file_is_unusable(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"this is not a video")
    vv = extract_views(p, NoFace())
    assert not vv.usable and vv.report["reason"]


def test_short_video_without_face_is_unusable(tmp_path):
    vv = extract_views(write_video(tmp_path / "short.mp4", 3), NoFace())
    assert not vv.usable and vv.report["reason"] == "videoda yüz bulunamadı"
    assert vv.report["n_sampled"] >= 1 and "ms" in vv.report


def test_video_view_names():
    assert is_video_view("video_0") and not is_video_view("right90")


def _p01_files(video: bytes | None = None) -> dict:
    fl = {v: (f"{v}.jpeg", (P01 / f"{v}.jpeg").read_bytes(), "image/jpeg")
          for v in ("front", "right45", "left45", "right90", "left90") if (P01 / f"{v}.jpeg").exists()}
    if video is not None:
        fl["video"] = ("video.mp4", video, "video/mp4")
    return fl


def _glb(body: dict):
    m = trimesh.load(BACKEND / "outputs" / body["model_id"] / "head.glb", force="mesh", process=False)
    return np.asarray(m.vertices), np.asarray(m.visual.material.baseColorTexture.convert("RGB"))


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


@needs_p01
def test_no_video_identical_to_photos_only(client, monkeypatch):
    """Video alanı yokken: video ağırlıkları açık da olsa kapalı da olsa mesh ve doku birebir aynı."""
    monkeypatch.setattr(main, "DEBUG_OVERLAYS", False)
    out = []
    for w in (0.0, 0.5):
        monkeypatch.setattr(fit_mod, "VIDEO_VIEW_WEIGHT", w)
        monkeypatch.setattr(main, "VIDEO_TEXTURE_WEIGHT", w)
        body = client.post("/reconstruct", files=_p01_files()).json()
        assert main.VIDEO_UNUSABLE_TR not in body["warnings"] and "video" in body["steps_ms"]
        out.append(_glb(body))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])


@needs_p01
@pytest.mark.parametrize("kind", ["garbage", "short"])
def test_broken_video_warns_and_still_reconstructs(client, monkeypatch, tmp_path, kind):
    """Varsayılan ayarlarla (video fit'te 0.25, dokuda 0): bozuk/kısa video → Türkçe uyarı, model yine üretilir."""
    assert fit_mod.VIDEO_VIEW_WEIGHT == 0.25 and main.VIDEO_TEXTURE_WEIGHT == 0.0
    monkeypatch.setattr(main, "DEBUG_OVERLAYS", False)
    data = b"\x00garbage" * 100 if kind == "garbage" else write_video(tmp_path / "s.mp4", 3).read_bytes()
    r = client.post("/reconstruct", files=_p01_files(data))
    assert r.status_code == 200
    body = r.json()
    assert main.VIDEO_UNUSABLE_TR in body["warnings"]
    V, _ = _glb(body)
    assert len(V) >= 5023 and not any(w.startswith("HATA") for w in body["warnings"])  # GLB: UV dikişinde bölünmüş vertex
