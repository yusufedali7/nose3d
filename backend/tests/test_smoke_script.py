"""scripts/smoke_e2e.py: embedding doğrulayıcısı (sentetik dosyalarla)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("smoke_e2e", Path(__file__).resolve().parents[2] / "scripts" / "smoke_e2e.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

FACES = np.arange(9976 * 3).reshape(9976, 3) % 5023


def write(tmp_path, **arrays) -> Path:
    p = tmp_path / "mediapipe_landmark_embedding.npz"
    np.savez(p, **arrays)
    return p


def good(n=105):
    rng = np.random.default_rng(0)
    b = rng.uniform(0.05, 1, (n, 3))
    return {
        "landmark_indices": rng.choice(478, n, replace=False).astype(np.int64),
        "lmk_face_idx": rng.integers(0, 9976, n),
        "lmk_b_coords": b / b.sum(1, keepdims=True),
    }


def test_valid_embedding(tmp_path):
    assert smoke.validate_embedding(write(tmp_path, **good()), FACES) == []


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda d: d.pop("lmk_b_coords"), "eksik anahtar"),
        (lambda d: d.update(lmk_face_idx=d["lmk_face_idx"][:-1]), "biçim"),
        (lambda d: d["landmark_indices"].__setitem__(0, 478), "landmark_indices"),
        (lambda d: d["landmark_indices"].__setitem__(1, d["landmark_indices"][0]), "tekrar"),
        (lambda d: d["lmk_face_idx"].__setitem__(0, 9976), "lmk_face_idx"),
        (lambda d: d.update(lmk_b_coords=d["lmk_b_coords"] * 2), "barisentrik"),
    ],
)
def test_invalid_embedding(tmp_path, mutate, fragment):
    d = good()
    mutate(d)
    problems = smoke.validate_embedding(write(tmp_path, **d), FACES)
    assert problems and any(fragment in p for p in problems), problems


def test_points_off_face_mask(tmp_path):
    d = good()
    face_mask = np.unique(FACES[d["lmk_face_idx"][:50]])  # noktaların yalnızca ~yarısı maskede
    problems = smoke.validate_embedding(write(tmp_path, **d), FACES, face_mask)
    assert any("yüz maskesinde" in p for p in problems)
