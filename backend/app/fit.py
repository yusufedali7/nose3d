"""Çok açılı FLAME fit: ortak şekil + görünüm başına poz/kamera.

Sahibi: A

Kamera: iğne deliği (pinhole), çözünürlük grubu başına ortak odak uzaklığı f (piksel, optimize edilir),
asal nokta görüntü merkezi. Görünüm başına dönme + öteleme.
DIŞA VERİLEN `Camera` OpenCV kuralındadır (texture.py / main.py ile aynı, B ile sözleşme):
  X_cv = R @ X_head + t  (x sağ, y aşağı, z ileri; z > 0 kameranın önü),  u = W/2 + f·x/z,  v = H/2 + f·y/z
  X_head: normalize kafa çerçevesi (metre, Y yukarı, Z öne, +X kişinin solu, orijin gözlerin ortası)
R = FLIP · R_head; R_head kafanın (GL benzeri) kamera çerçevesindeki dönüşüdür: yaw>0 → kişinin sağ
yanağı görünür (right45 ≈ +45°). `Camera.R_head`, `Camera.yaw_deg`, `Camera.from_head_pose` yardımcıdır.

Not — global ölçek: perspektif izdüşümde (k·X, k·t) aynı görüntüyü verir; ölçek fotoğraflardan
gözlemlenemez. Bu yüzden ölçek 1'de sabittir, boyut şekil β'ya kalır; metrik ölçek scale.py (B) işidir.

Aşamalar: 1) rijit (poz + f), 2a) şekil ilk 100 bileşen, 2b) SHAPE_COMPONENTS > 100 ise o kadar bileşen
(kayıp artarsa 2a'ya dönülür).

Hiperparametre ön ayarı (NOSE3D_FIT_PRESET, varsayılan "ava256"; "legacy" = eski sentetik ayar):
  ava256 : λ_β 1e-5, 100 bileşen, burun landmark ×8, göz/ağız ×1 — Ava256 gerçek değerli benchmark'ında
           (16 denek, tools/benchmark_nose.py) 5 katlı çapraz doğrulamayla seçildi: burun hatası 4.91 → 3.85 mm
           (dışarıda tutulan katlar), > 0.3 mm kötüleşen 2/16. Eski ayar biasli sentetik veride seçilmişti ve
           burnu FLAME ortalamasına çekiyordu (kanat genişliği hatası ~ −0.66 × ortalamadan uzaklık).
  legacy : λ_β 1e-4, 300 bileşen, burun ×3, göz/ağız ×2.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from app.flame_model import NUM_VERTICES, _rodrigues

log = logging.getLogger(__name__)

VIEW_YAW_DEG = {"front": 0.0, "right45": 45.0, "left45": -45.0}
FLIP = np.diag([1.0, -1.0, -1.0])  # GL → OpenCV kamera ekseni

FIT_PRESETS = {
    "ava256": {"SHAPE_PRIOR": 1e-5, "SHAPE_COMPONENTS": 100, "W_NOSE": 8.0, "W_EYE_MOUTH": 1.0},
    "legacy": {"SHAPE_PRIOR": 1e-4, "SHAPE_COMPONENTS": 300, "W_NOSE": 3.0, "W_EYE_MOUTH": 2.0},
}
FAR_SIDE_X = 0.02  # m; ±45°'de uzak yanaktaki (|x| > bu) noktalar atılır
STEPS_RIGID, STEPS_SHAPE100, STEPS_SHAPE300 = 60, 150, 50
FOCAL_PRIOR = 1e-3  # (log f − log f0)²
VIDEO_PREFIX = "video_"  # video_frames.extract_views görünümleri: tek ortak odak, düşük ağırlık
# Fotoğraf görünümü = 1; 0 → video fit'e girmez. Varsayılan 0.25 (video bonusu): p05'te (tek videolu kişi)
# ön/±45 px hatası 0.06–0.21 düştü, left90 +0.13 px arttı, şekil farkı ≤ 1.3 mm; daha yüksek ağırlıkta left90 daha çok bozuluyor.
VIDEO_VIEW_WEIGHT = float(os.environ.get("NOSE3D_VIDEO_FIT_WEIGHT", "0.25"))
# Landmark başına 3B düzeltme (kafa çerçevesi): MediaPipe noktası ile embedding noktası arasındaki sistematik
# kayma. Model landmark'ı L_k + δ_k fit edilir → embedding noktası gerçek yere oturur. Dosya: tools/experiments/
# lmk_corr/lmk_corr.py üretir ({"offsets_mm": [[x,y,z]×105], ...}; tutarsız landmark'lar 0).
# VARSAYILAN AÇIK: paketteki app/lmk_correction.json (Ava256'dan, CC BY-NC 4.0 → ticari olmayan; 41 landmark;
# CV 36 denek: burun 3.81 → 3.45 mm, yüz 3.62 → 3.36 mm). NOSE3D_LMK_CORRECTION=off → kapalı; başka değer = dosya yolu.
LMK_CORRECTION_DEFAULT = Path(__file__).with_name("lmk_correction.json")
LMK_CORRECTION_OFF = ("off", "0", "none", "false")
LMK_CORRECTION_PATH = os.environ.get("NOSE3D_LMK_CORRECTION", "").strip() or str(LMK_CORRECTION_DEFAULT)


def load_lmk_offset(path: str | Path | None = None) -> np.ndarray | None:
    """(105, 3) metre ya da None (kapalı)."""
    path = path if path is not None else LMK_CORRECTION_PATH
    if not path or str(path).lower() in LMK_CORRECTION_OFF:
        return None
    import json

    off = np.asarray(json.loads(Path(path).read_text(encoding="utf-8"))["offsets_mm"], dtype=np.float64) / 1000.0
    if off.shape != (105, 3):
        raise ValueError(f"landmark düzeltmesi (105, 3) olmalı, {off.shape} geldi: {path}")
    return off


W_NOSE = W_EYE_MOUTH = SHAPE_PRIOR = 0.0
SHAPE_COMPONENTS = 100
FIT_PRESET = ""


def set_preset(name: str) -> None:
    """Fit hiperparametrelerini ön ayardan kurar (modül genelinde; çağrı anında okunur)."""
    if name not in FIT_PRESETS:
        raise ValueError(f"bilinmeyen fit ön ayarı {name!r}; seçenekler {sorted(FIT_PRESETS)}")
    global FIT_PRESET
    globals().update(FIT_PRESETS[name])
    FIT_PRESET = name


set_preset(os.environ.get("NOSE3D_FIT_PRESET", "ava256"))


@dataclass
class Camera:
    """Görünüm başına kamera: dönme R (3x3), öteleme t (3,), odak uzaklığı (piksel). OpenCV kuralı."""

    R: np.ndarray
    t: np.ndarray
    focal: float
    image_size: tuple[int, int]  # (H, W)

    def project(self, X: np.ndarray) -> np.ndarray:
        """(N, 3) kafa çerçevesi → (N, 2) piksel (x sağ, y aşağı)."""
        Xc = X @ self.R.T + self.t
        H, W = self.image_size
        d = Xc[:, 2]
        return np.stack([W / 2 + self.focal * Xc[:, 0] / d, H / 2 + self.focal * Xc[:, 1] / d], 1)

    @classmethod
    def from_head_pose(cls, R_head, t_gl, focal: float, image_size) -> "Camera":
        """GL benzeri (R_head, t; kamera −Z'ye bakar) pozdan OpenCV kamerası kurar (sentetik render/test için)."""
        return cls(FLIP @ np.asarray(R_head, float), FLIP @ np.asarray(t_gl, float), float(focal), tuple(image_size))

    @property
    def R_head(self) -> np.ndarray:
        """Kafa dönüşü (FLIP · R)."""
        return FLIP @ self.R

    @property
    def yaw_deg(self) -> float:
        """Baş yaw'ı (derece); > 0 → kişinin sağ yanağı görünür."""
        Rh = self.R_head
        return float(np.degrees(np.arctan2(Rh[0, 2], Rh[2, 2])))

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
    eye_centers: np.ndarray | None = None  # (2, 3) sol, sağ göz küresi merkezi (metre) → scale.py mesh IPD'si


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


SWAP_MIN_YAW_DEG = 15.0  # MediaPipe bu kadar net ters yöndeyse dosya adları ters (sağ ↔ sol) sayılır


def init_yaw(view: str, mp_yaw: float) -> float:
    """Görünüm başına başlangıç yaw'ı ve görünür taraf seçimi (visible_mask) için yaw.

    - Ad bilinmiyor (ör. right90/left90): MediaPipe'ın yaw'ı.
    - MediaPipe, adın yaw'ına 30°'den yakın: MediaPipe'ın yaw'ı (gerçek çekim açısı).
    - MediaPipe net biçimde TERS yönde (|yaw| ≥ 15°, işaret farklı): dosya adları ters → MediaPipe'ın yaw'ı.
      Eskiden adınki (±45) kullanılıyordu: görünür taraf maskesi yanlış yanağı seçiyordu.
    - Diğer (aynı yönde ama çok farklı, ör. 45 adına 80): MediaPipe güvenilmez, adın yaw'ı.
    """
    named = VIEW_YAW_DEG.get(view)
    if named is None or abs(mp_yaw - named) < 30:
        return mp_yaw
    if named != 0 and abs(mp_yaw) >= SWAP_MIN_YAW_DEG and np.sign(mp_yaw) != np.sign(named):
        log.warning("fit: %s fotoğrafı ters yöne bakıyor (MediaPipe yaw %.0f°): sağ/sol dosya adları ters olabilir",
                    view, mp_yaw)
        return mp_yaw
    return named


def _rvec_from_euler(yaw: float, pitch: float, roll: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_rotvec()


class _Problem(torch.nn.Module):
    def __init__(self, flame, dets: dict, views: list[str], lmk_mask: np.ndarray | None = None,
                 lmk_offset: np.ndarray | None = None) -> None:
        super().__init__()
        dev = flame.device
        self.__dict__["flame"] = flame  # alt modül olarak kaydetme (state_dict'e girmesin)
        self.views = views
        self.lmk_offset = (None if lmk_offset is None
                           else torch.as_tensor(lmk_offset, dtype=torch.float32, device=dev))
        n = len(views)
        self.shape = torch.nn.Parameter(torch.zeros(1, 300, device=dev))
        # Odak uzaklığı (çözünürlük, kaynak) grubu başına ortak: fotoğraflar aynı telefon/çekim ayarı;
        # video kareleri ayrı, kendi aralarında tek ortak odak
        key = lambda v: (tuple(dets[v].image_size), v.startswith(VIDEO_PREFIX))  # noqa: E731
        groups = sorted({key(v) for v in views})
        sizes = [g[0] for g in groups]
        self.group = torch.as_tensor([groups.index(key(v)) for v in views], device=dev)
        f0 = np.array([1.2 * max(hw) for hw in sizes])
        self.log_f = torch.nn.Parameter(torch.as_tensor(np.log(f0), dtype=torch.float32, device=dev))
        self.log_f0 = torch.as_tensor(np.log(f0), dtype=torch.float32, device=dev)
        self.rvec = torch.nn.Parameter(torch.zeros(n, 3, device=dev))
        self.txy = torch.nn.Parameter(torch.zeros(n, 2, device=dev))  # metre
        self.log_z = torch.nn.Parameter(torch.zeros(n, device=dev))
        self.shape_mask = torch.zeros(1, 300, device=dev)

        w = landmark_weights(flame)
        tgt, wts, size, centers = [], [], [], []
        for v in views:
            d = dets[v]
            yaw = init_yaw(v, d.yaw)
            vis = visible_mask(flame, yaw)
            tgt.append(d.points105)
            wts.append(w * vis * (1.0 if lmk_mask is None else lmk_mask))
            p = d.points105
            size.append(np.linalg.norm(p.max(0) - p.min(0)))
            H, W = d.image_size
            centers.append((W / 2, H / 2))
            self._init_view(len(tgt) - 1, d, yaw, float(f0[groups.index(key(v))]))
        self.tgt = torch.as_tensor(np.stack(tgt), dtype=torch.float32, device=dev)
        wts = np.stack(wts)
        view_w = np.array([VIDEO_VIEW_WEIGHT if v.startswith(VIDEO_PREFIX) else 1.0 for v in views])
        self.w = torch.as_tensor(wts / wts.sum(1, keepdims=True) * view_w[:, None], dtype=torch.float32, device=dev)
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
        if not with_landmarks:
            return V0, None
        L = (self.flame.landmarks(V) - o)[0]
        return V0, (L if self.lmk_offset is None else L + self.lmk_offset)

    def project(self, X: torch.Tensor) -> torch.Tensor:
        """(P, 3) → (views, P, 2)."""
        R = self.flip @ _rodrigues(self.rvec)  # (n, 3, 3)
        t = torch.cat([self.txy, torch.exp(self.log_z)[:, None]], 1)
        Xc = torch.einsum("nij,pj->npi", R, X) + t[:, None]
        f = torch.exp(self.log_f)[self.group][:, None, None]
        return self.c[:, None] + f * Xc[..., :2] / Xc[..., 2:3]

    def loss(self):
        _, L = self.head()
        err2 = (self.project(L) - self.tgt).square().sum(-1)  # (n, 105)
        data = ((err2 * self.w).sum(1) / self.size2).sum()
        reg = SHAPE_PRIOR * (self.shape * self.shape_mask).square().sum() + FOCAL_PRIOR * (self.log_f - self.log_f0).square().sum()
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
    """2a: şekil ilk 100 bileşen; 2b: SHAPE_COMPONENTS (> 100 ise) — kayıp artarsa 2a sonucuna dönülür."""
    t0 = time.perf_counter()
    prob.shape_mask[:, :100] = 1
    loss100 = prob.run(pose + [{"params": [prob.log_f], "lr": 0.005}, {"params": [prob.shape], "lr": 0.05}],
                       STEPS_SHAPE100, hist)
    steps_ms["shape100"] = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    if SHAPE_COMPONENTS <= 100:
        steps_ms["shape300"] = 0
        return
    saved = {k: v.detach().clone() for k, v in prob.state_dict().items()}
    prob.shape_mask[:, :SHAPE_COMPONENTS] = 1
    slow_pose = [dict(g, lr=g["lr"] * 0.25) for g in pose]  # Adam yeniden başlarken pozu sarsmasın
    loss300 = prob.run(slow_pose + [{"params": [prob.shape], "lr": 0.02}], STEPS_SHAPE300, hist)
    if not loss300 <= loss100:  # kararsız → 100 bileşene dön
        prob.load_state_dict(saved)
        prob.shape_mask[:, 100:] = 0
        log.warning("fit: 300 bileşen kaybı artırdı (%.3g > %.3g), 100 bileşenle devam", loss300, loss100)
    steps_ms["shape300"] = round((time.perf_counter() - t0) * 1000)


def fit_detections(flame, dets: dict, debug_dir: Path | None = None, images: dict | None = None,
                   rigid_only: bool = False, views: list[str] | None = None,
                   shape: np.ndarray | None = None, lmk_mask: np.ndarray | None = None,
                   lmk_offset: np.ndarray | None | str = "env") -> FitResult:
    """Önceden bulunmuş landmark'lardan (`landmarks.Detection`) çok açılı fit.

    views: kullanılacak görünümler (varsayılan: yüz bulunan TÜM görünümler, ör. right90/left90 dahil;
        yaw başlangıcı MediaPipe'ın kendi tahmini, uzak yan noktaları atılır). "video_<i>" görünümleri
        (video_frames) kendi ortak odaklarıyla ve VIDEO_VIEW_WEIGHT ağırlığıyla girer.
    rigid_only: yalnızca 1. aşama (poz + f) — debug overlay için.
    shape: verilirse şekil bu β'da DONDURULUR ve yalnızca poz + f fit edilir (ayrılmış görünüm testi).
    lmk_mask: (105,) bool; yalnızca bu landmark'lar kayba girer (ör. burun hariç poz fit'i).
    lmk_offset: (105, 3) metre landmark düzeltmesi; "env" → NOSE3D_LMK_CORRECTION (varsayılan paketteki json; "off" → kapalı), None → kapalı.
    """
    if isinstance(lmk_offset, str):
        lmk_offset = load_lmk_offset()
    known = [v for v in VIEW_YAW_DEG if v in dets]
    views = views or known + sorted(v for v in dets if v not in VIEW_YAW_DEG)
    views = [v for v in views if dets.get(v) is not None and (VIDEO_VIEW_WEIGHT > 0 or not v.startswith(VIDEO_PREFIX))]
    prob = _Problem(flame, dets, views, lmk_mask, lmk_offset)
    if shape is not None:
        with torch.no_grad():
            prob.shape[0] = torch.as_tensor(shape, dtype=torch.float32, device=prob.shape.device)
        prob.shape_mask[:] = 1
        rigid_only = True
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
    with torch.no_grad():  # OpenCV kamerası: R_cv = FLIP·R_head, t_cv = (tx, ty, z)
        R = FLIP[None] @ _rodrigues(prob.rvec).cpu().numpy()
        t = torch.cat([prob.txy, torch.exp(prob.log_z)[:, None]], 1).cpu().numpy()
    fs = torch.exp(prob.log_f)[prob.group].detach().cpu().numpy()
    w = prob.w.cpu().numpy() > 0
    err = np.sqrt(err2.cpu().numpy())
    res = FitResult(
        vertices=V0.cpu().numpy().astype(np.float64),
        shape=(prob.shape * prob.shape_mask).detach().cpu().numpy()[0],
        cameras={v: Camera(R[i], t[i], float(fs[i]), tuple(dets[v].image_size)) for i, v in enumerate(views)},
        loss_history=hist,
        px_error={v: float(err[i][w[i]].mean()) for i, v in enumerate(views)},
        steps_ms=steps_ms,
        eye_centers=np.stack([V0.cpu().numpy()[flame.masks[k]].mean(0) for k in ("left_eyeball", "right_eyeball")]),
    )
    assert res.vertices.shape == (NUM_VERTICES, 3)
    log.info("fit: %s ms, px hata %s, f=%s", steps_ms, {k: round(e, 2) for k, e in res.px_error.items()},
             sorted({round(float(x)) for x in fs}))
    if debug_dir is not None and images is not None:
        from app.landmarks import save_fit_overlay

        L0 = flame.landmarks(torch.as_tensor(res.vertices, dtype=torch.float32, device=flame.device)[None])[0].detach().cpu().numpy()
        if lmk_offset is not None:
            L0 = L0 + lmk_offset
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


def warmup_fit(flame) -> None:
    """Sentetik landmark'larla küçük bir fit: CUDA/Adam çekirdeklerini ısıtır (sunucu açılışı)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        L = flame.landmarks(flame.v_template[None])[0]
        L = (L - flame.eye_midpoint(flame.v_template[None])).cpu().numpy().astype(np.float64)
    dets = {}
    for v, yaw in VIEW_YAW_DEG.items():
        from scipy.spatial.transform import Rotation

        cam = Camera.from_head_pose(Rotation.from_rotvec(_rvec_from_euler(yaw, 0, 0)).as_matrix(), np.array([0, 0, -0.6]), 1000.0, (1024, 768))
        dets[v] = _det_from_points(cam.project(L), np.zeros(len(L)), (1024, 768), (yaw, 0.0, 0.0))
    global STEPS_RIGID, STEPS_SHAPE100, STEPS_SHAPE300
    saved = STEPS_RIGID, STEPS_SHAPE100, STEPS_SHAPE300
    STEPS_RIGID, STEPS_SHAPE100, STEPS_SHAPE300 = 5, 5, 5
    try:
        fit_detections(flame, dets)
    finally:
        STEPS_RIGID, STEPS_SHAPE100, STEPS_SHAPE300 = saved
    log.info("fit ısınması: %d ms", (time.perf_counter() - t0) * 1000)


def _det_from_points(points105: np.ndarray, depth105: np.ndarray, image_size, angles):
    from app.landmarks import Detection

    return Detection(image_size=tuple(image_size), points478=np.zeros((478, 2)), depth478=np.zeros(478),
                     points105=points105, yaw=angles[0], pitch=angles[1], roll=angles[2], ms=0)


def _angles_from_points(flame, lm478: np.ndarray) -> tuple[float, float, float]:
    """MediaPipe 3B noktalarından (x, y, göreli z) baş açıları: 105 noktayı FLAME şablon landmark'larına
    benzerlik hizalar (Umeyama), dönüşün tersini YXZ Euler'e çevirir. Kural landmarks.py ile aynı."""
    from scipy.spatial.transform import Rotation

    with torch.no_grad():
        L = flame.landmarks(flame.v_template[None])[0].cpu().numpy()
    idx = flame.mp_landmark_indices
    P = np.stack([lm478[idx, 0], -lm478[idx, 1], -lm478[idx, 2]], 1)  # GL benzeri: y yukarı, z kameraya
    mu_s, mu_d = L.mean(0), P.mean(0)
    U, _, Vt = np.linalg.svd((P - mu_d).T @ (L - mu_s))
    E = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt  # kafa → kamera
    yaw, pitch, roll = Rotation.from_matrix(R).as_euler("YXZ", degrees=True)
    return float(yaw), float(pitch), float(roll)


def fit_multiview(flame, landmarks_by_view: dict[str, np.ndarray], image_sizes: dict[str, tuple[int, int]]) -> FitResult:
    """Sözleşme (main.py): landmark dizilerinden çok açılı FLAME fit.

    Args:
        flame: `FlameModel`.
        landmarks_by_view: görünüm → (478, 3) MediaPipe noktaları (`landmarks.detect_landmarks`).
        image_sizes: görünüm → (H, W).
    """
    dets = {}
    for v, lm in landmarks_by_view.items():
        if lm is None:
            continue
        lm = np.asarray(lm, dtype=np.float64)
        d = _det_from_points(lm[flame.mp_landmark_indices, :2], lm[:, 2], image_sizes[v], _angles_from_points(flame, lm))
        d.points478, d.depth478 = lm[:, :2], lm[:, 2]
        dets[v] = d
    return fit_detections(flame, dets)


def fit_photos(views: dict[str, str | Path], asset_dir: Path | None = None, debug_dir: Path | None = None,
               flame=None, lm=None, rigid_only: bool = False) -> FitResult:
    """{front, right45, left45 [, right90, left90, ...]: fotoğraf yolu} → FitResult.

    Yüz bulunan tüm görünümler fit'e girer; bulunamayan atlanır (front zorunlu).
    """
    from app.landmarks import load_image

    asset_dir = asset_dir or Path(__file__).resolve().parents[1] / "assets"
    if flame is None or lm is None:
        flame, lm = _models(asset_dir)
    t0 = time.perf_counter()
    images = {v: load_image(Path(p)) for v, p in views.items()}
    dets = {v: d for v, im in images.items() if (d := lm.detect(im)) is not None}
    if "front" not in dets:
        raise ValueError("Ön fotoğrafta yüz bulunamadı")
    lm_ms = round((time.perf_counter() - t0) * 1000)
    res = fit_detections(flame, dets, debug_dir=debug_dir, images=images, rigid_only=rigid_only)
    res.steps_ms = {"landmarks": lm_ms, **res.steps_ms}
    return res
