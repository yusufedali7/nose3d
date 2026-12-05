"""Fotoğraf kontrolleri (yüz var mı, bulanıklık, poz, karanlık, küçük yüz).

Sahibi: D + B. (v0.1 için A tarafından MİNİMAL sürüm yazıldı — D/B dilediği gibi geliştirsin.)

Çıktı biçimi contracts/api.md → POST /check `issues` listesi:
{"view": "front", "code": "NO_FACE|BLUR|POSE|DARK|SMALL_FACE", "message_tr": "..."}

Poz kuralı (landmarks.py): yaw > 0 → kişinin SAĞ yanağı görünür (right45 ≈ +45°).
MediaPipe büyük açıları küçük okur (p01: gerçek ~45° → 27–34°, profil → 52°/−60°); eşikler buna göre.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ISSUE_CODES = ("NO_FACE", "BLUR", "POSE", "DARK", "SMALL_FACE")
VIEWS = ("front", "right45", "left45", "right90", "left90")

FRONT_MAX_YAW = 12.0
SIDE45_MIN_YAW = 20.0
SIDE90_MIN_YAW = 35.0
BLUR_MIN = 35.0  # yüz kırpması 256 px genişliğe ölçeklenmiş Laplasyen varyansı (p01 net: 74–169, σ=2 bulanık: 22)
DARK_MAX = 60.0  # yüz kırpması ortalama parlaklık (0–255)
SMALL_FACE_MAX = 0.15  # yüz genişliği / görüntü genişliği

MESSAGES = {
    "NO_FACE": "Yüz bulunamadı. Yüzünüz tam görünecek şekilde yeniden çekin.",
    "BLUR": "Fotoğraf bulanık. Lütfen telefonu sabit tutarak yeniden çekin.",
    "DARK": "Işık yetersiz. Daha aydınlık bir yerde yeniden çekin.",
    "SMALL_FACE": "Yüz çok küçük. Telefonu biraz daha yaklaştırın.",
}
POSE_MESSAGES = {
    "front": "Ön fotoğrafta doğrudan kameraya bakın; başınızı çevirmeyin.",
    "right45": "Sağ çapraz fotoğrafta başınızı yaklaşık 45° çevirin: sağ yanağınız görünmeli.",
    "left45": "Sol çapraz fotoğrafta başınızı yaklaşık 45° çevirin: sol yanağınız görünmeli.",
    "right90": "Sağ profil fotoğrafında başınızı tam yana çevirin: sağ yanağınız görünmeli.",
    "left90": "Sol profil fotoğrafında başınızı tam yana çevirin: sol yanağınız görünmeli.",
}

_LANDMARKER = None


def _landmarker():
    """FaceLandmarker'ı bir kez yükler (assets/ altında adıyla aranır)."""
    global _LANDMARKER
    if _LANDMARKER is None:
        from app.flame_model import find_asset
        from app.landmarks import load_landmarker

        _LANDMARKER = load_landmarker(find_asset(Path(__file__).resolve().parents[1] / "assets", "face_landmarker.task"))
    return _LANDMARKER


def _pose_ok(view: str, yaw: float) -> bool:
    if view == "front":
        return abs(yaw) < FRONT_MAX_YAW
    if view == "right45":
        return yaw > SIDE45_MIN_YAW
    if view == "left45":
        return yaw < -SIDE45_MIN_YAW
    if view == "right90":
        return yaw > SIDE90_MIN_YAW
    if view == "left90":
        return yaw < -SIDE90_MIN_YAW
    return True


def _issue(view: str, code: str, message: str | None = None) -> dict:
    return {"view": view, "code": code, "message_tr": message or MESSAGES[code]}


def check_image(view: str, image: np.ndarray, landmarker=None) -> list[dict]:
    """Tek bir görüntüyü kontrol eder.

    Args:
        view: "front" | "right45" | "left45" | "right90" | "left90".
        image: HxWx3 RGB uint8.

    Returns:
        Sorun listesi (boşsa görüntü uygun). Yüz yoksa yalnızca NO_FACE döner.
    """
    import cv2

    from app.landmarks import _detect_raw, _euler_from_matrix

    out = _detect_raw(landmarker or _landmarker(), image)
    if out is None:
        return [_issue(view, "NO_FACE")]
    lm, M = out
    issues = []
    H, W = image.shape[:2]
    x0, y0 = np.clip(lm[:, :2].min(0), 0, [W - 1, H - 1]).astype(int)
    x1, y1 = np.clip(lm[:, :2].max(0), 0, [W - 1, H - 1]).astype(int)
    if (x1 - x0) / W < SMALL_FACE_MAX:
        issues.append(_issue(view, "SMALL_FACE"))
    gray = cv2.cvtColor(image[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_RGB2GRAY)
    if gray.size and gray.mean() < DARK_MAX:
        issues.append(_issue(view, "DARK"))
    if gray.size:
        k = 256 / max(gray.shape[1], 1)
        g = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        if cv2.Laplacian(g, cv2.CV_64F).var() < BLUR_MIN:
            issues.append(_issue(view, "BLUR"))
    if M is not None and not _pose_ok(view, _euler_from_matrix(M)[0]):
        issues.append(_issue(view, "POSE", POSE_MESSAGES.get(view)))
    return issues


def check_images(images: dict[str, np.ndarray]) -> list[dict]:
    """Tüm görünümleri kontrol eder; `check_image` sonuçlarını birleştirir."""
    issues: list[dict] = []
    for view, img in images.items():
        if img is not None:
            issues += check_image(view, img)
    return issues
