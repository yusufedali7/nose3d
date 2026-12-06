"""Burun iyileştirme: burun bandında vertex ofsetleri δ + yan profil (±90°) siluet kaybı.

Sahibi: A

Burnu kişiye özgü yapan adım (plan §3.1 ★).
  1. Profil girdisi: right90 / left90 fotoğrafı VEYA videodan bir kare (yol ya da HxWx3 RGB dizi).
  2. Segmentasyon: MediaPipe selfie segmenter (kişi / arka plan) → her satırda burnun baktığı yöndeki
     en dış kişi pikseli = ön profil eğrisi (alın → çene).
  3. Profil kamerası: kendi odak uzaklığı (farklı çözünürlük), yaw ±90 (görünüm adından), şekil sabit;
     yalnızca poz fit'i: FLAME'in izdüşen ön profili ↔ foto profil eğrisi (alın/çene/dudak ağırlıklı).
  4. Burun δ: burun profil noktaları ↔ foto profil eğrisi chamfer'ı + Laplasyen pürüzsüzlük + zayıf ayna
     simetrisi + ön/±45 burun landmark tutarlılığı; ‖δ‖ ≤ 6 mm HER ADIMDAN SONRA izdüşümle sert sınır.
Profil görünümü yoksa iyileştirme atlanır ve landmark fit'i değişmeden döner.

±45°'de görüntü kenarına dayalı deneme ve MediaPipe 3B nokta denemesi sentetik doğrulamada burnu
iyileştirmedi (bkz. tools/validate_nose.py); bu yüzden yalnızca profil kullanılır.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fnn

log = logging.getLogger(__name__)

PROFILE_VIEWS = {"right90": 1.0, "left90": -1.0}  # yaw işareti: right90 → +90°, burun görüntünün sağına
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
RING_M = 0.010  # burun maskesi etrafındaki geçiş halkası
CAP_M = 0.006  # ‖δ‖ sert üst sınırı
ENVELOPE_M = 0.0015  # profil zarfı: ±1.5 mm satır penceresinde en öndeki vertex
POSE_STEPS, NOSE_STEPS = 150, 150
YAW_SIGMA_DEG = 5.0  # profil yaw'ı ±90° etrafında
MIDLINE_M = 0.015  # profil adayları: orta hattan en çok 15 mm (yaw ±10° payı)
W_LAP, W_SYM, W_LMK = 2e4, 1e3, 1.0


# ----------------------------------------------------------------------------- ortak δ motoru
class NoseBand:
    """Burun + halka vertex'leri, halka ağırlıkları, Laplasyen kenarları, ayna çiftleri."""

    def __init__(self, flame, V0: np.ndarray, nose_mask: np.ndarray) -> None:
        from scipy.spatial import cKDTree

        nose = np.asarray(nose_mask)
        d, _ = cKDTree(V0[nose]).query(V0)
        region = np.where(d < RING_M)[0]
        w = np.clip(1 - (d[region] / RING_M) ** 2, 0, 1) ** 2
        w[np.isin(region, nose)] = 1.0
        self.idx, self.w, self.core = region, w, np.isin(region, nose)
        pos = -np.ones(len(V0), dtype=np.int64)
        pos[region] = np.arange(len(region))
        fr = flame.faces[np.isin(flame.faces, region).all(1)]
        e = np.unique(np.sort(np.concatenate([fr[:, [0, 1]], fr[:, [1, 2]], fr[:, [2, 0]]]), 1), axis=0)
        self.lap_i, self.lap_j = pos[e[:, 0]], pos[e[:, 1]]
        dm, jm = cKDTree(V0[region]).query(V0[region] * np.array([-1, 1, 1]))
        ok = dm < 0.0015
        self.mir_i, self.mir_j = np.arange(len(region))[ok], jm[ok]


def optimize_band(V0: torch.Tensor, band: NoseBand, data_fn, steps: int, lr: float = 2e-4) -> tuple[torch.Tensor, list]:
    """δ (yalnızca bantta) için Adam; her adımdan sonra ‖w·δ‖ ≤ CAP_M izdüşümü."""
    dev = V0.device
    idx = torch.as_tensor(band.idx, device=dev)
    w = torch.as_tensor(band.w, dtype=torch.float32, device=dev)[:, None]
    li, lj = torch.as_tensor(band.lap_i, device=dev), torch.as_tensor(band.lap_j, device=dev)
    mi, mj = torch.as_tensor(band.mir_i, device=dev), torch.as_tensor(band.mir_j, device=dev)
    flipx = torch.tensor([-1.0, 1.0, 1.0], device=dev)
    delta = torch.zeros(len(band.idx), 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    hist = []
    for _ in range(steps):
        opt.zero_grad()
        D = delta * w
        V = V0.index_add(0, idx, D)
        lap = torch.zeros_like(D).index_add(0, li, D[lj] - D[li]).index_add(0, lj, D[li] - D[lj])
        loss = data_fn(V) + W_LAP * lap.square().sum(-1).mean() + W_SYM * (D[mi] - D[mj] * flipx).square().sum(-1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():  # sert sınır: izdüşüm
            n = (delta * w).norm(dim=1)
            delta.mul_(torch.clamp(CAP_M / (n + 1e-12), max=1.0)[:, None])
        hist.append(loss.item())
    with torch.no_grad():
        return V0.index_add(0, idx, delta * w), hist


def _nose_landmark_term(flame, fit_result, dets: dict | None, dev):
    """Ön/±45 burun landmark'ları (fit kameralarıyla) — profil δ'sının yanal kaymasını engeller."""
    if not dets:
        return lambda V: 0.0
    from app.fit import landmark_weights, visible_mask

    nose_l = landmark_weights(flame) >= 3.0
    terms = []
    for v, d in dets.items():
        cam = fit_result.cameras.get(v)
        if cam is None or d is None:
            continue
        vis = visible_mask(flame, np.degrees(np.arctan2(cam.R[0, 2], -cam.R[2, 2]))) & nose_l
        p = d.points105
        H, W = cam.image_size
        terms.append((torch.as_tensor(cam.R, dtype=torch.float32, device=dev), torch.as_tensor(cam.t, dtype=torch.float32, device=dev),
                      float(cam.focal), torch.tensor([W / 2, H / 2], dtype=torch.float32, device=dev),
                      torch.as_tensor(p[vis], dtype=torch.float32, device=dev), torch.as_tensor(np.where(vis)[0], device=dev),
                      float(np.square(np.linalg.norm(p.max(0) - p.min(0))))))

    def fn(V):
        L = flame.landmarks(V[None])[0]
        out = 0.0
        for R, t, f, c, tgt, li, size2 in terms:
            Xc = L[li] @ R.T + t
            out = out + (c + f * Xc[:, :2] / Xc[:, 2:3] - tgt).square().sum(-1).mean() / size2
        return W_LMK * out

    return fn


# ----------------------------------------------------------------------------- A: MediaPipe 3B ipucu (deney)
def _umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3)
    E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = (sig * np.diag(E)).sum() / S.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def refine_nose_mp3d(flame, fit_result, dets: dict, nose_mask: np.ndarray, report: dict | None = None) -> np.ndarray:
    """DENEY: 478 MediaPipe 3B noktası 105 eşlemeyle FLAME'e benzerlik hizalanır; burun bandında Huber
    nokta-düzlem kaybı. Sentetik doğrulamada geçmezse pipeline'da kullanılmaz."""
    dev = flame.device
    V0np = np.asarray(fit_result.vertices)
    V0 = torch.as_tensor(V0np, dtype=torch.float32, device=dev)
    band = NoseBand(flame, V0np, nose_mask)
    with torch.no_grad():
        L = flame.landmarks(V0[None])[0].cpu().numpy()
    clouds = []
    for v, d in dets.items():
        if d is None or v not in ("front", "right45", "left45"):
            continue
        P = np.stack([d.points478[:, 0], -d.points478[:, 1], -d.depth478], 1)
        s, R, t = _umeyama(P[flame.mp_landmark_indices], L)
        clouds.append((P * s) @ R.T + t)
    from scipy.spatial import cKDTree

    tree = cKDTree(V0np)
    core = set(band.idx[band.core].tolist())
    pts = []
    for C in clouds:
        _, j = tree.query(C)
        pts.append(C[[i for i in range(len(C)) if j[i] in core]])
    P = torch.as_tensor(np.concatenate(pts), dtype=torch.float32, device=dev)
    bidx = torch.as_tensor(band.idx, device=dev)
    faces_t = torch.as_tensor(flame.faces, device=dev)

    def data(V):
        with torch.no_grad():
            Vb = V[bidx]
            j = torch.cdist(P, Vb).argmin(1)
            fn = torch.cross(V[faces_t[:, 1]] - V[faces_t[:, 0]], V[faces_t[:, 2]] - V[faces_t[:, 0]], dim=1)
            vn = torch.zeros_like(V).index_add(0, faces_t.flatten(), fn.repeat_interleave(3, 0))
            n = Fnn.normalize(vn[bidx][j], dim=1)
        r = ((P - V[bidx][j]) * n).sum(1)
        return 50.0 * Fnn.huber_loss(r * 1000, torch.zeros_like(r), delta=1.0)  # mm cinsinden Huber

    V, _ = optimize_band(V0, band, data, NOSE_STEPS)
    if report is not None:
        report["mp_points"] = int(len(P))
    return V.cpu().numpy().astype(np.float64)


# ----------------------------------------------------------------------------- B: profil (±90°)
def load_profile_input(src, view: str, landmarks=None, every_s: float = 0.3) -> np.ndarray:
    """Profil görüntüsü: HxWx3 RGB dizi, fotoğraf yolu veya video yolu.

    Video için ~every_s saniyede bir kare örneklenir; MediaPipe yaw'ı görünümün işaretinde en büyük
    olan kare seçilir (landmarks verilmezse ortadaki kare). video.py (D) doğrudan kare de verebilir.
    """
    if isinstance(src, np.ndarray):
        return src
    path = Path(src)
    if path.suffix.lower() not in VIDEO_EXTS:
        from app.landmarks import load_image

        return load_image(path)
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps * every_s))
    frames = []
    for i in range(0, max(n, 1), step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            frames.append(fr[..., ::-1].copy())
    cap.release()
    if not frames:
        raise ValueError(f"{path}: kare okunamadı")
    if landmarks is None:
        return frames[len(frames) // 2]
    sign = PROFILE_VIEWS[view]
    best, best_yaw = frames[len(frames) // 2], -np.inf
    for fr in frames:
        d = landmarks.detect(fr)
        if d is not None and sign * d.yaw > best_yaw:
            best, best_yaw = fr, sign * d.yaw
    return best


class Segmenter:
    """MediaPipe selfie segmenter (kişi/arka plan); sunucu açılışında bir kez kurulur."""

    def __init__(self, asset_dir: Path) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        from app.flame_model import find_asset

        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(find_asset(asset_dir, "selfie_segmenter.tflite"))),
            output_confidence_masks=True, output_category_mask=False)
        self.seg = vision.ImageSegmenter.create_from_options(opts)

    def mask(self, image: np.ndarray) -> np.ndarray:
        """HxW float güven (kişi) haritası, 0..1."""
        import mediapipe as mp

        res = self.seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
        conf = res.confidence_masks[-1].numpy_view()
        return np.asarray(conf, dtype=np.float32).reshape(image.shape[:2])


def photo_profile_curve(conf: np.ndarray, side: float) -> np.ndarray:
    """Her satırda burun yönündeki en dış kişi sınırı (alt-piksel, güven=0.5 geçişi). (H,) x; yoksa NaN."""
    H, W = conf.shape
    fg = conf > 0.5
    x = np.full(H, np.nan)
    for r in np.where(fg.any(1))[0]:
        cols = np.where(fg[r])[0]
        c = cols.max() if side > 0 else cols.min()
        nxt = c + (1 if side > 0 else -1)
        if 0 <= nxt < W:
            a, b = conf[r, c], conf[r, nxt]
            x[r] = c + (1 if side > 0 else -1) * float(np.clip((a - 0.5) / (a - b + 1e-6), 0, 1))
        else:
            x[r] = c
    return x


@dataclass
class ProfileView:
    view: str
    image: np.ndarray
    side: float
    curve: np.ndarray  # (H,) foto profil x
    camera: object = None  # fit.Camera
    info: dict | None = None
    cam_module: object = None  # _ProfileCam (δ aşamasında tekrar kullanılır)


def _envelope(uv: torch.Tensor, side: float, h_px: float) -> torch.Tensor:
    """±h_px satır penceresinde burun yönünde en dış olan noktalar (profil zarfı) → bool maske."""
    with torch.no_grad():
        x, y = side * uv[:, 0], uv[:, 1]
        near = (y[:, None] - y[None, :]).abs() < h_px
        best = torch.where(near, x[None, :].expand(len(x), -1), torch.tensor(-1e9, device=uv.device)).max(1).values
        return x >= best - 1e-6


def _curve_dt(curve: np.ndarray, shape, rows: tuple[int, int], tau: float) -> np.ndarray:
    """Profil eğrisi (yalnızca rows aralığında) → kırpılmış uzaklık dönüşümü."""
    import cv2

    H, W = shape
    m = np.zeros((H, W), np.uint8)
    r0, r1 = max(0, rows[0]), min(H, rows[1])
    ys = np.arange(r0, r1)
    xs = curve[r0:r1]
    ok = np.isfinite(xs)
    pts = np.stack([xs[ok], ys[ok]], 1)
    if len(pts) > 1:
        cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 1, 1)
    dt = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
    return np.minimum(dt, tau).astype(np.float32)


def _sample(dt: torch.Tensor, uv: torch.Tensor, H: int, W: int) -> torch.Tensor:
    grid = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], 1)[None, None]
    return Fnn.grid_sample(dt, grid, align_corners=True, padding_mode="border")[0, 0, 0]


class _ProfileCam(torch.nn.Module):
    """Profil kamerası: R_head = Ry(yaw0 + dyaw) Rx(pitch) Rz(roll). Siluet yaw'ı zayıf belirler
    (60°'de yanak konturu da eğriye uyar) → dyaw'a güçlü öncül (σ = YAW_SIGMA_DEG)."""

    def __init__(self, yaw_deg: float, H: int, W: int, dev) -> None:
        super().__init__()
        self.yaw0 = float(np.radians(yaw_deg))
        self.ang = torch.nn.Parameter(torch.zeros(3, device=dev))  # dyaw, pitch, roll (radyan)
        self.txy = torch.nn.Parameter(torch.zeros(2, device=dev))
        self.log_z = torch.nn.Parameter(torch.tensor(0.0, device=dev))
        self.f0 = 1.2 * max(H, W)
        self.log_f = torch.nn.Parameter(torch.tensor(float(np.log(self.f0)), device=dev))
        self.c = torch.tensor([W / 2, H / 2], dtype=torch.float32, device=dev)
        self.flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=dev))

    def Rt(self):
        y, p, r = self.yaw0 + self.ang[0], self.ang[1], self.ang[2]
        o, z = torch.ones((), device=y.device), torch.zeros((), device=y.device)
        Ry = torch.stack([torch.cos(y), z, torch.sin(y), z, o, z, -torch.sin(y), z, torch.cos(y)]).view(3, 3)
        Rx = torch.stack([o, z, z, z, torch.cos(p), -torch.sin(p), z, torch.sin(p), torch.cos(p)]).view(3, 3)
        Rz = torch.stack([torch.cos(r), -torch.sin(r), z, torch.sin(r), torch.cos(r), z, z, z, o]).view(3, 3)
        return self.flip @ (Ry @ Rx @ Rz), torch.cat([self.txy, torch.exp(self.log_z)[None]])

    def prior(self):
        return (self.ang[0] / np.radians(YAW_SIGMA_DEG)) ** 2 + 1e-3 * (self.log_f - np.log(self.f0)) ** 2

    def project(self, X):
        R, t = self.Rt()
        Xc = X @ R.T + t
        return self.c + torch.exp(self.log_f) * Xc[:, :2] / Xc[:, 2:3]

    def envelope_px(self) -> float:
        return ENVELOPE_M * float(torch.exp(self.log_f)) / float(torch.exp(self.log_z))

    def camera(self, H, W):
        from app.fit import Camera

        with torch.no_grad():
            R, t = self.Rt()
            return Camera(R.cpu().numpy().astype(np.float64), t.cpu().numpy().astype(np.float64), float(torch.exp(self.log_f)), (H, W))


class ProfileSampler:
    """Orta hat yakınındaki (|x| < MIDLINE_M) yüz kenarları boyunca yoğun örnekler → profil zarfı adayları.

    Yalnızca vertex kullanmak burunda 12–16 profil noktası veriyordu (3–4 px gürültü); kenar örnekleri
    zarfı süreklileştirir. Göz küreleri hariç; poz fit'inde burun örnekleri düşük ağırlıklıdır.
    """

    def __init__(self, flame, V0: np.ndarray, dev) -> None:
        m = flame.masks
        ids = np.union1d(np.union1d(m["face"], m["forehead"]), np.union1d(m["nose"], m["lips"]))
        ids = np.setdiff1d(ids, np.union1d(m["left_eyeball"], m["right_eyeball"]))
        ids = ids[np.abs(V0[ids, 0]) < MIDLINE_M]
        f = flame.faces[np.isin(flame.faces, ids).all(1)]
        e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
        t = np.linspace(0, 1, 4)[:-1]  # 0, 1/3, 2/3 (+ diğer uç başka kenarın 0'ı)
        ei, ej, tt = np.repeat(e[:, 0], len(t)), np.repeat(e[:, 1], len(t)), np.tile(t, len(e))
        nose = np.isin(ei, m["nose"]) & np.isin(ej, m["nose"])
        self.ei, self.ej = torch.as_tensor(ei, device=dev), torch.as_tensor(ej, device=dev)
        self.t = torch.as_tensor(tt, dtype=torch.float32, device=dev)[:, None]
        self.is_nose = torch.as_tensor(nose, device=dev)
        self.w = torch.as_tensor(np.where(nose, 0.3, 1.0), dtype=torch.float32, device=dev)

    def points(self, V: torch.Tensor) -> torch.Tensor:
        return V[self.ei] * (1 - self.t) + V[self.ej] * self.t


def _curve_points(curve: np.ndarray, r0: int, r1: int, dev) -> torch.Tensor:
    ys = np.arange(max(0, r0), min(len(curve), r1))
    xs = curve[ys]
    ok = np.isfinite(xs)
    return torch.as_tensor(np.stack([xs[ok], ys[ok]], 1), dtype=torch.float32, device=dev)


def fit_profile_camera(flame, V0: torch.Tensor, pv: ProfileView, sampler: ProfileSampler) -> None:
    """Şekil sabit; profil kamerasının pozunu + odak uzaklığını foto profil eğrisine oturtur.

    Kayıp iki yönlü chamfer: model zarfı → foto eğrisi (DT) ve foto eğrisi → model zarfı (kayma olmasın).
    """
    dev = V0.device
    H, W = pv.image.shape[:2]
    L = max(H, W)
    X = sampler.points(V0)
    cam = _ProfileCam(90.0 * pv.side, H, W, dev)

    # Başlatma: burun ucu ↔ eğrinin üst %60'ındaki en dış noktası; kafa tepesi ↔ maskenin ilk satırı
    curve = pv.curve
    rows = np.where(np.isfinite(curve))[0]
    top = rows.min()
    Xnp = V0.detach().cpu().numpy()
    tip3 = Xnp[flame.masks["nose"]][np.argmax(Xnp[flame.masks["nose"], 2])]
    head_h = Xnp[:, 1].max() - tip3[1]
    search = rows[(rows > top) & (rows < top + 0.6 * (rows.max() - top))]
    tip_row = search[np.argmax(pv.side * curve[search])]
    with torch.no_grad():
        z = cam.f0 * head_h / max(tip_row - top, 1)
        cam.log_z.fill_(float(np.log(z)))
        uv_tip = cam.project(torch.as_tensor(tip3, dtype=torch.float32, device=dev)[None])[0]
        tgt = torch.tensor([curve[tip_row], tip_row], dtype=torch.float32, device=dev)
        cam.txy += (tgt - uv_tip) * z / cam.f0

    hist = []
    for tau_k in (0.06, 0.015):  # kaba → ince
        tau = tau_k * L
        with torch.no_grad():
            uv = cam.project(X)
            r0, r1 = int(uv[:, 1].min()) - 5, int(uv[:, 1].max()) + 5
        dt = torch.as_tensor(_curve_dt(curve, (H, W), (r0, r1), tau), device=dev)[None, None]
        opt = torch.optim.Adam([{"params": [cam.ang], "lr": 0.01}, {"params": [cam.txy], "lr": 0.002},
                                {"params": [cam.log_z, cam.log_f], "lr": 0.01}])
        for _ in range(POSE_STEPS // 2):
            opt.zero_grad()
            uv = cam.project(X)
            sel = _envelope(uv, pv.side, cam.envelope_px())
            env, w = uv[sel], sampler.w[sel]
            fwd = (w * (_sample(dt, env, H, W) / tau).square()).sum() / w.sum()
            with torch.no_grad():
                C = _curve_points(curve, int(env[:, 1].min()), int(env[:, 1].max()) + 1, dev)
            bwd = (torch.cdist(C, env).min(1).values.clamp(max=tau) / tau).square().mean()
            loss = fwd + bwd + 0.05 * cam.prior()
            loss.backward()
            opt.step()
            hist.append(loss.item())
    pv.camera, pv.cam_module = cam.camera(H, W), cam
    pv.info = {"pose_loss": [hist[0], hist[-1]], "focal": pv.camera.focal}


def _nose_profile_px(sampler: ProfileSampler, V: torch.Tensor, pv: ProfileView):
    """(burun profil zarfı noktaları, tüm profil zarfı noktaları) piksel — overlay ve ölçüm için."""
    with torch.no_grad():
        uv = pv.cam_module.project(sampler.points(V))
        sel = _envelope(uv, pv.side, pv.cam_module.envelope_px())
        return uv[sel & sampler.is_nose].cpu().numpy(), uv[sel].cpu().numpy()


def refine_nose(flame, fit_result, images: dict, nose_mask: np.ndarray, dets: dict | None = None,
                debug_dir: Path | None = None, report: dict | None = None, segmenter: Segmenter | None = None,
                asset_dir: Path | None = None) -> np.ndarray:
    """Burun bölgesini yan profil(ler)e oturtur.

    Args:
        flame: `FlameModel`.
        fit_result: `fit.FitResult` (vertices normalize çerçevede).
        images: görünüm → HxWx3 RGB, foto yolu veya video yolu. Kullanılan: right90, left90.
        nose_mask: burun vertex indeksleri.
        dets: ön/±45 `Detection`'ları (burun landmark tutarlılığı için; isteğe bağlı).
        debug_dir: verilirse `<görünüm>_profile_before_after.png`.
        report: verilirse profil hataları (px), kameralar, süre.

    Returns:
        (5023, 3) vertex'ler. Profil görünümü yoksa fit_result.vertices DEĞİŞMEDEN döner.
    """
    t_start = time.perf_counter()
    V0np = np.asarray(fit_result.vertices, dtype=np.float64)
    srcs = {v: images[v] for v in PROFILE_VIEWS if images.get(v) is not None}
    if not srcs:
        log.info("nose_refine: profil görünümü yok → landmark fit'i değişmeden döner")
        if report is not None:
            report.update({"skipped": True, "reason": "no_profile_view"})
        return V0np

    dev = flame.device
    if segmenter is None:
        segmenter = Segmenter(asset_dir or Path(__file__).resolve().parents[1] / "assets")
    V0 = torch.as_tensor(V0np, dtype=torch.float32, device=dev)
    sampler = ProfileSampler(flame, V0np, dev)
    pvs = []
    for v, src in srcs.items():
        img = load_profile_input(src, v)
        side = PROFILE_VIEWS[v]
        pv = ProfileView(v, img, side, photo_profile_curve(segmenter.mask(img), side))
        if np.isfinite(pv.curve).sum() < 50:
            log.warning("nose_refine: %s segmentasyonu boş, atlanıyor", v)
            continue
        fit_profile_camera(flame, V0, pv, sampler)
        pvs.append(pv)
    if not pvs:
        if report is not None:
            report.update({"skipped": True, "reason": "segmentation_failed"})
        return V0np

    dts = []
    for pv in pvs:
        H, W = pv.image.shape[:2]
        tau = 0.012 * max(H, W)
        uvn, _ = _nose_profile_px(sampler, V0, pv)
        r0, r1 = int(uvn[:, 1].min()) - 10, int(uvn[:, 1].max()) + 10
        dts.append((torch.as_tensor(_curve_dt(pv.curve, (H, W), (r0, r1), tau), device=dev)[None, None], tau, H, W))
    lmk_fn = _nose_landmark_term(flame, fit_result, dets, dev)

    def profile_err(V, pv, dt, H, W):
        uv = pv.cam_module.project(sampler.points(V))
        sel = _envelope(uv, pv.side, pv.cam_module.envelope_px())
        return _sample(dt, uv[sel & sampler.is_nose], H, W)

    def data(V):
        loss = 0.0
        for pv, (dt, tau, H, W) in zip(pvs, dts):
            loss = loss + (profile_err(V, pv, dt, H, W) / tau).square().mean()
        return loss + lmk_fn(V)

    band = NoseBand(flame, V0np, nose_mask)
    V, _ = optimize_band(V0, band, data, NOSE_STEPS)
    out = V.cpu().numpy().astype(np.float64)

    info = {"skipped": False, "ms": round((time.perf_counter() - t_start) * 1000), "views": {}}
    with torch.no_grad():
        for pv, (dt, tau, H, W) in zip(pvs, dts):
            b, a = profile_err(V0, pv, dt, H, W), profile_err(V, pv, dt, H, W)
            info["views"][pv.view] = {"profile_px_before": float(b.mean()), "profile_px_after": float(a.mean()),
                                      "focal": pv.camera.focal, "camera": pv.camera.to_dict()}
    dmm = 1000 * np.linalg.norm(out - V0np, axis=1)
    info["max_offset_mm"] = float(dmm.max())
    info["mean_offset_nose_mm"] = float(dmm[np.asarray(nose_mask)].mean())
    log.info("nose_refine: %d ms, %s, maks ofset %.2f mm", info["ms"],
             {k: (round(x["profile_px_before"], 1), round(x["profile_px_after"], 1)) for k, x in info["views"].items()},
             info["max_offset_mm"])
    if report is not None:
        report.update(info)
    if debug_dir is not None:
        for pv in pvs:
            nb, allb = _nose_profile_px(sampler, V0, pv)
            na, _ = _nose_profile_px(sampler, V, pv)
            vi = info["views"][pv.view]
            save_profile_overlay(pv, allb, nb, na, Path(debug_dir) / f"{pv.view}_profile_before_after.png",
                                 vi["profile_px_before"], vi["profile_px_after"])
    return out


def save_profile_overlay(pv: ProfileView, prof_all, nose_before, nose_after, out_path: Path, err_b, err_a) -> None:
    """Yan yana kırpma: ÖNCE (kırmızı burun profili) | SONRA (yeşil). Sarı = foto profil eğrisi,
    mavi noktalar = FLAME yüz profili (poz fit'i sonrası)."""
    import cv2

    H, W = pv.image.shape[:2]
    pts = np.concatenate([prof_all, nose_before, nose_after])
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    m = int(0.25 * max(x1 - x0, y1 - y0)) + 20
    x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    base = np.ascontiguousarray(pv.image[y0:y1, x0:x1, ::-1]).copy()
    k = 700 / max(base.shape[:2])
    base = cv2.resize(base, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    ys = np.arange(y0, y1)
    cx = pv.curve[y0:y1]
    ok = np.isfinite(cx)
    curve_px = np.round((np.stack([cx[ok], ys[ok]], 1) - [x0, y0]) * k).astype(np.int32)
    panels = []
    for nose, color, title, err in ((nose_before, (0, 0, 255), "ONCE", err_b), (nose_after, (0, 255, 0), "SONRA", err_a)):
        p = base.copy()
        cv2.polylines(p, [curve_px], False, (0, 230, 255), 2, cv2.LINE_AA)
        for x, y in np.round((prof_all - [x0, y0]) * k).astype(int):
            cv2.circle(p, (x, y), 2, (255, 160, 0), -1, cv2.LINE_AA)
        q = np.round((nose[np.argsort(nose[:, 1])] - [x0, y0]) * k).astype(np.int32)
        cv2.polylines(p, [q], False, color, 2, cv2.LINE_AA)
        label = f"{title}  burun profil hata {err:.1f} px"
        cv2.putText(p, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(p, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        panels.append(p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.concatenate([panels[0], np.full((panels[0].shape[0], 8, 3), 255, np.uint8), panels[1]], 1))
