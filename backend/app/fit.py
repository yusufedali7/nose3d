"""Çok açılı FLAME fit: ortak şekil + görünüm başına poz/kamera.

Sahibi: A

Kamera: iğne deliği (pinhole), tüm görünümlerde ORTAK odak uzaklığı f (piksel, optimize edilir),
asal nokta görüntü merkezi. Görünüm başına dönme (eksen-açı) + öteleme.
  X_head : normalize kafa çerçevesi (metre, Y yukarı, Z öne, +X kişinin solu, orijin gözlerin ortası)
  X_cv   = R @ X_head + t      (OpenCV kamera: x sağ, y aşağı, z ileri)    R = diag(1,-1,-1) @ R_head
  u = cx + f X_cv/Z_cv,  v = cy + f Y_cv/Z_cv
R_head, kafanın GL kamera çerçevesindeki dönüşüdür: yaw>0 → kişinin sağ yanağı görünür (right45 ≈ +45°).

Not — global ölçek: perspektif izdüşümde (k·X, k·t) aynı görüntüyü verir; ölçek fotoğraflardan
gözlemlenemez. Bu yüzden ölçek 1'de sabittir, boyut şekil β'ya kalır; metrik ölçek scale.py (B) işidir.

Aşamalar: 1) rijit (poz + f), 2a) şekil ilk 100 bileşen, 2b) 300 bileşen (kayıp artarsa 2a'ya dönülür).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from app.flame_model import NUM_VERTICES, _rodrigues

log = logging.getLogger(__name__)

VIEW_YAW_DEG = {"front": 0.0, "right45": 45.0, "left45": -45.0}
FLIP = np.diag([1.0, -1.0, -1.0])  # GL → OpenCV kamera ekseni

W_NOSE, W_EYE_MOUTH = 3.0, 2.0
FAR_SIDE_X = 0.02  # m; ±45°'de uzak yanaktaki (|x| > bu) noktalar atılır
STEPS_RIGID, STEPS_SHAPE100, STEPS_SHAPE300 = 60, 150, 50
SHAPE_PRIOR = 1e-4  # λ_β ‖β‖²; 3 sentetik kişide taranarak seçildi (2e-6…2e-3; yüz hatası en düşük)
FOCAL_PRIOR = 1e-3  # (log f − log f0)²


@dataclass
class Camera:
    """Görünüm başına kamera: dönme R (3x3), öteleme t (3,), odak uzaklığı (piksel). OpenCV kuralı."""

    R: np.ndarray
    t: np.ndarray
    focal: float
    image_size: tuple[int, int]  # (H, W)

    def project(self, X: np.ndarray) -> np.ndarray:
        """(N, 3) kafa çerçevesi → (N, 2) piksel."""
        Xc = X @ self.R.T + self.t
        H, W = self.image_size
        return np.stack([W / 2 + self.focal * Xc[:, 0] / Xc[:, 2], H / 2 + self.focal * Xc[:, 1] / Xc[:, 2]], 1)

    def to_dict(self) -> dict:
        return {"R": self.R.tolist(), "t": self.t.tolist(), "focal": self.focal, "image_size": list(self.image_size)}


@dataclass
class FitResult:
    vertices: np.ndarray  # (5023, 3) metre, normalize çerçeve
    shape: np.ndarray  # β (300,)
    cameras: dict[str, Camera] = field(default_factory=dict)  # görünüm → kamera
    loss_history: list[float] = field(default_factory=list)
    px_error: dict[str, float] = field(default_factory=dict)  # görünüm → ortalama landmark hatası (px)
    steps_ms: dict[str, int] = field(default_factory=dict)


def landmark_weights(flame) -> np.ndarray:
    """(105,) ağırlık: burun ×3 (üçgeni tümüyle burun maskesinde), göz/ağız ×2, diğer ×1."""
    tri = flame.lmk_faces.cpu().numpy()
    inside = lambda m: np.isin(tri, flame.masks[m]).all(1)  # noqa: E731
    w = np.ones(len(tri))
    w[inside("eye_region") | inside("lips")] = W_EYE_MOUTH
    w[inside("nose")] = W_NOSE
    return w


def visible_mask(flame, yaw_deg: float) -> np.ndarray:
    """±45°'de uzak yandaki landmark'ları atar (yaw>0: sağ yanak görünür → +X tarafı uzak)."""
    with torch.no_grad():
        x = flame.landmarks(flame.v_template[None])[0, :, 0].cpu().numpy()
    if yaw_deg > 20:
        return x < FAR_SIDE_X
    if yaw_deg < -20:
        return x > -FAR_SIDE_X
    return np.ones_like(x, dtype=bool)


def _rvec_from_euler(yaw: float, pitch: float, roll: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_rotvec()


class _Problem(torch.nn.Module):
    def __init__(self, flame, dets: dict, views: list[str], f0: float) -> None:
        super().__init__()
        dev = flame.device
        self.__dict__["flame"] = flame  # alt modül olarak kaydetme (state_dict'e girmesin)
        self.views = views
        n = len(views)
        self.shape = torch.nn.Parameter(torch.zeros(1, 300, device=dev))
        self.log_f = torch.nn.Parameter(torch.tensor(np.log(f0), dtype=torch.float32, device=dev))
        self.log_f0 = float(np.log(f0))
        self.rvec = torch.nn.Parameter(torch.zeros(n, 3, device=dev))
        self.txy = torch.nn.Parameter(torch.zeros(n, 2, device=dev))  # metre
        self.log_z = torch.nn.Parameter(torch.zeros(n, device=dev))
        self.shape_mask = torch.zeros(1, 300, device=dev)

        w = landmark_weights(flame)
        tgt, wts, size, centers = [], [], [], []
        for v in views:
            d = dets[v]
            yaw = d.yaw if abs(d.yaw - VIEW_YAW_DEG.get(v, d.yaw)) < 30 else VIEW_YAW_DEG[v]
            vis = visible_mask(flame, yaw)
            tgt.append(d.points105)
            wts.append(w * vis)
            p = d.points105
            size.append(np.linalg.norm(p.max(0) - p.min(0)))
            H, W = d.image_size
            centers.append((W / 2, H / 2))
            self._init_view(len(tgt) - 1, d, yaw, f0)
        self.tgt = torch.as_tensor(np.stack(tgt), dtype=torch.float32, device=dev)
        wts = np.stack(wts)
        self.w = torch.as_tensor(wts / wts.sum(1, keepdims=True), dtype=torch.float32, device=dev)
        self.size2 = torch.as_tensor(np.square(size), dtype=torch.float32, device=dev)
        self.c = torch.as_tensor(np.array(centers), dtype=torch.float32, device=dev)
        self.flip = torch.as_tensor(FLIP, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _init_view(self, i: int, d, yaw: float, f: float) -> None:
        """Dönmeyi MediaPipe açılarından, derinliği/ötelemeyi nokta yayılımından başlatır."""
        rv = _rvec_from_euler(yaw, d.pitch, d.roll)
        self.rvec[i] = torch.as_tensor(rv, dtype=torch.float32)
        L = self.flame.landmarks(self.flame.v_template[None])[0]
        L = (L - self.flame.eye_midpoint(self.flame.v_template[None])).cpu().numpy()
        from scipy.spatial.transform import Rotation

        Xc = L @ (FLIP @ Rotation.from_rotvec(rv).as_matrix()).T
        z = f * Xc[:, 1].std() / d.points105[:, 1].std()  # dikey yayılım yaw'a duyarsız
        H, W = d.image_size
        mu = d.points105.mean(0)
        tx = (mu[0] - W / 2) * z / f - Xc[:, 0].mean()
        ty = (mu[1] - H / 2) * z / f - Xc[:, 1].mean()
        self.txy[i] = torch.tensor([tx, ty])
        self.log_z[i] = float(np.log(z))

    def head(self, with_landmarks: bool = True):
        V = self.flame(shape=self.shape * self.shape_mask)
        o = self.flame.eye_midpoint(V)[:, None]
        V0 = (V - o)[0]
        return (V0, (self.flame.landmarks(V) - o)[0]) if with_landmarks else (V0, None)

    def project(self, X: torch.Tensor) -> torch.Tensor:
        """(P, 3) → (views, P, 2)."""
        R = self.flip @ _rodrigues(self.rvec)  # (n, 3, 3)
        t = torch.cat([self.txy, torch.exp(self.log_z)[:, None]], 1)
        Xc = torch.einsum("nij,pj->npi", R, X) + t[:, None]
        f = torch.exp(self.log_f)
        return self.c[:, None] + f * Xc[..., :2] / Xc[..., 2:3]

    def loss(self):
        _, L = self.head()
        err2 = (self.project(L) - self.tgt).square().sum(-1)  # (n, 105)
        data = ((err2 * self.w).sum(1) / self.size2).sum()
        reg = SHAPE_PRIOR * (self.shape * self.shape_mask).square().sum() + FOCAL_PRIOR * (self.log_f - self.log_f0) ** 2
        return data + reg, err2

    def run(self, params: list[dict], steps: int, history: list[float]) -> float:
        opt = torch.optim.Adam(params)
        best, stall = float("inf"), 0
        for _ in range(steps):
            opt.zero_grad()
            loss, _ = self.loss()
            loss.backward()
            opt.step()
            history.append(loss.item())
            if history[-1] < best * (1 - 1e-4):
                best, stall = history[-1], 0
            elif (stall := stall + 1) >= 15:  # erken durdurma
                break
        return history[-1]


def _shape_stages(prob: _Problem, pose: list[dict], hist: list[float], steps_ms: dict[str, int]) -> None:
    """2a: şekil ilk 100 bileşen; 2b: 300 bileşen — kayıp artarsa 2a sonucuna dönülür."""
    t0 = time.perf_counter()
    prob.shape_mask[:, :100] = 1
    loss100 = prob.run(pose + [{"params": [prob.log_f], "lr": 0.005}, {"params": [prob.shape], "lr": 0.05}],
                       STEPS_SHAPE100, hist)
    steps_ms["shape100"] = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    saved = {k: v.detach().clone() for k, v in prob.state_dict().items()}
    prob.shape_mask[:, :] = 1
    slow_pose = [dict(g, lr=g["lr"] * 0.25) for g in pose]  # Adam yeniden başlarken pozu sarsmasın
    loss300 = prob.run(slow_pose + [{"params": [prob.shape], "lr": 0.02}], STEPS_SHAPE300, hist)
    if not loss300 <= loss100:  # kararsız → 100 bileşene dön
        prob.load_state_dict(saved)
        prob.shape_mask[:, 100:] = 0
        log.warning("fit: 300 bileşen kaybı artırdı (%.3g > %.3g), 100 bileşenle devam", loss300, loss100)
    steps_ms["shape300"] = round((time.perf_counter() - t0) * 1000)


def fit_detections(flame, dets: dict, debug_dir: Path | None = None, images: dict | None = None,
                   rigid_only: bool = False) -> FitResult:
    """Önceden bulunmuş landmark'lardan (`landmarks.Detection`) çok açılı fit.

    rigid_only: yalnızca 1. aşama (ortalama şekil, poz + f) — debug overlay için.
    """
    # Yalnızca 0°/±45° (MediaPipe ±90°'de güvenilmez; profil nose_refine.py'de siluetle kullanılır)
    views = [v for v in VIEW_YAW_DEG if v in dets and dets[v] is not None]
    long_side = max(max(dets[v].image_size) for v in views)
    prob = _Problem(flame, dets, views, f0=1.2 * long_side)
    hist: list[float] = []
    steps_ms: dict[str, int] = {}
    pose = [{"params": [prob.rvec], "lr": 0.01}, {"params": [prob.txy], "lr": 0.002}, {"params": [prob.log_z], "lr": 0.01}]

    t0 = time.perf_counter()
    prob.run(pose + [{"params": [prob.log_f], "lr": 0.01}], STEPS_RIGID, hist)
    steps_ms["rigid"] = round((time.perf_counter() - t0) * 1000)

    if not rigid_only:
        _shape_stages(prob, pose, hist, steps_ms)

    with torch.no_grad():
        V0, _ = prob.head()
        _, err2 = prob.loss()
    with torch.no_grad():
        R = (prob.flip @ _rodrigues(prob.rvec)).cpu().numpy()
        t = torch.cat([prob.txy, torch.exp(prob.log_z)[:, None]], 1).cpu().numpy()
    f = float(torch.exp(prob.log_f))
    w = prob.w.cpu().numpy() > 0
    err = np.sqrt(err2.cpu().numpy())
    res = FitResult(
        vertices=V0.cpu().numpy().astype(np.float64),
        shape=(prob.shape * prob.shape_mask).detach().cpu().numpy()[0],
        cameras={v: Camera(R[i], t[i], f, tuple(dets[v].image_size)) for i, v in enumerate(views)},
        loss_history=hist,
        px_error={v: float(err[i][w[i]].mean()) for i, v in enumerate(views)},
        steps_ms=steps_ms,
    )
    assert res.vertices.shape == (NUM_VERTICES, 3)
    log.info("fit: %s ms, px hata %s, f=%.0f", steps_ms, {k: round(e, 2) for k, e in res.px_error.items()}, f)
    if debug_dir is not None and images is not None:
        from app.landmarks import save_fit_overlay

        L0 = flame.landmarks(torch.as_tensor(res.vertices, dtype=torch.float32, device=flame.device)[None])[0].detach().cpu().numpy()
        for i, v in enumerate(views):
            cam = res.cameras[v]
            save_fit_overlay(images[v], dets[v].points105, cam.project(L0), res.vertices, flame.faces, cam,
                             Path(debug_dir) / f"{v}_overlay.png", used=w[i])
    return res


_MODELS: dict = {}


def _models(asset_dir: Path):
    """FLAME + FaceLandmarker'ı bir kez yükler (sunucu yoksa betikler için)."""
    if not _MODELS:
        from app.flame_model import load_flame
        from app.landmarks import Landmarks

        flame = load_flame(asset_dir)
        _MODELS["flame"] = flame
        _MODELS["lm"] = Landmarks(asset_dir, flame.mp_landmark_indices)
    return _MODELS["flame"], _MODELS["lm"]


def fit_multiview(views: dict[str, str | Path], asset_dir: Path | None = None, debug_dir: Path | None = None,
                  flame=None, lm=None, rigid_only: bool = False) -> FitResult:
    """{front, right45, left45: fotoğraf yolu} → FitResult. Yüz bulunamayan görünüm atlanır (front zorunlu)."""
    from app.landmarks import load_image

    asset_dir = asset_dir or Path(__file__).resolve().parents[1] / "assets"
    if flame is None or lm is None:
        flame, lm = _models(asset_dir)
    t0 = time.perf_counter()
    images = {v: load_image(Path(p)) for v, p in views.items() if v in VIEW_YAW_DEG}
    dets = {v: d for v, im in images.items() if (d := lm.detect(im)) is not None}
    if "front" not in dets:
        raise ValueError("Ön fotoğrafta yüz bulunamadı")
    lm_ms = round((time.perf_counter() - t0) * 1000)
    res = fit_detections(flame, dets, debug_dir=debug_dir, images=images, rigid_only=rigid_only)
    res.steps_ms = {"landmarks": lm_ms, **res.steps_ms}
    return res
