"""Yoğun (5023 vertex) görüntü sinyaliyle çok görünümlü FLAME şekil fit'i. Varsayılan AÇIK (NOSE3D_DENSE=0 → kapalı).

Sahibi: B (varsayılanı açma kararı: A, 6 Ara — Ava256 doğrulama ölçümü aşağıda)

Açıkken `main.py`, MediaPipe-105 fit'inin ardından `refit()` çağırır; ağırlık/timm yoksa, başarısız ya da şüpheli ise
temel fit aynen kalır. Hazır model (RealDenseFace, Li Linzhou, MIT; ağ kodu `app/rdf/`) yalnızca ÇIKARIM yapar,
eğitim yoktur: kare başına her FLAME vertex'inin görüntü koordinatı, göreli derinliği ve belirsizliği tahmin edilir.
Şekil β, kişi başına çevrimdışı optimizasyonla (Adam, tüm görünümlerde ortak) bulunur.

Ağırlıklar repoya girmez (backend/assets/rdf/, bkz. scripts/download_assets.md):
    vits.pth (274 MB, ViT-S)  ya da  vitb.pth (904 MB)   — NOSE3D_RDF_SIZE=vits|vitb
    flame_assets.npz          (vertex_uvs, vis_edges, faces)

Ölçüm A (benchmark_nose.py, RealDenseFace'in 13 doğrulama kişisi — ağ bunları eğitimde görmedi; 3 foto, tam işlem hattı
fit → refit → refine_nose): burun 3,44 → 2,30 mm, yüz 3,21 → 2,73 mm; > 0,3 mm kötüleşen 0/13, iyileşen 10/13;
yedeğe düşen 0/13. p01–p06, p08 ve London'ın 20 kişisinde render'lar doğal (debug/dense_on_off/, debug/london_dense/).
Ölçüm B (aynı 13 kişi, refit kod yolu, burun maskesi, iris ölçeği; farklı metrik): 3 foto 4,23 mm → +profiller 3,90 →
+profiller+yerel burun 3,68 (12/13 iyi); kemer hatası 0,90 → 0,44 mm. Telefon fotoğrafında doğruluk ölçülmedi.
London 20 kişi: 20/20 kabul. NOSE3D_DENSE_DEPTH>0 göreli derinlik terimi: Ava'da ort. kazanç yok, bu yüzden kapalı.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import fit as fit_mod

log = logging.getLogger("nose3d.dense")

ASSET_DIR = Path(os.environ.get("NOSE3D_RDF_DIR", Path(__file__).resolve().parent.parent / "assets" / "rdf"))
MODEL_SIZE = os.environ.get("NOSE3D_RDF_SIZE", "vits")
ENABLED = os.environ.get("NOSE3D_DENSE", "1").strip().lower() not in ("0", "off", "false", "none")
TARGET = 512
ENLARGE = 1.3
SHAPE_COMPS = 100
EXP_COMPS = 50
PRIOR_SHAPE, PRIOR_EXP, PRIOR_FOCAL = 1e-6, 1e-5, 1e-4  # veri terimi (px/yüz boyutu)² ölçeğinde; büyük önsel β'yı ortalamaya yapıştırır
STEPS_RIGID, STEPS_FULL = 150, 250
W_DEPTH = float(os.environ.get("NOSE3D_DENSE_DEPTH", "0"))  # göreli derinlik terimi ağırlığı (0 = kapalı)
TRIM = 0.75  # hata dağılımının bu çeyreğinin üstündeki aykırı vertex'ler elenir
MAX_BETA_NORM = 12.0  # şüpheli çözüm kapısı (100 bileşen; tipik ≈ 3–6)
MAX_PX_FRAC = 0.04  # ortalama yoğun hata / yüz genişliği bunu aşarsa temel fit korunur
_CFG = {
    "vits": dict(dino_encoder="vit_small_plus_patch16_dinov3.lvd1689m", dpt_feature_dim=128, decoder_blocks=4, decoder_heads=6, dpt_mode="b",
                 reverse_enc_feats=True, reverse_dec_feats=True, add_dec_pe=True, scale_coord=1.0, scale_depth=8.0),
    "vitb": None,  # vitb yapılandırması için resmî configs/model/vitb.yaml değerleri gerekir; şimdilik yalnızca vits
}
DENSE_VIEWS = ("front", "right45", "left45", "right90", "left90")
PROFILE_VIEWS = ("right90", "left90")  # MediaPipe profilde çoğu zaman yüz bulamaz; yoğun ağ bulur → kamera PnP ile
USE_PROFILES = os.environ.get("NOSE3D_DENSE_PROFILES", "1") == "1"
PNP_MIN_INLIER = 0.3
# Yerel burun serbestliği: β fit'inden sonra yalnızca burun maskesindeki vertex'lere yumuşak/simetrik kayma (FLAME şekil
# uzayı kemeri düzleştiriyor). Ağırlıklar mm² ölçeğinde; 0 = kapalı.
W_LOCAL = float(os.environ.get("NOSE3D_DENSE_LOCAL", "7e-7"))  # Laplace ağırlığı; büyüdükçe daha düz (0 = kapalı). Ava 13 kişi: 1e-5 → 1e-6 iyileştirdi; 5e-7 kemeri artırdı ama burun ucunu sivri/köşeli yaptı (kişi 3), 2e-7 kanatta kırışık; 7e-7 uç yuvarlak kalır (6 Ara)
LOCAL_MAG, LOCAL_SYM, LOCAL_STEPS = 0.05, 1.0, 200  # W_LOCAL'a göre oranlar  # profil kamerası: güvenli vertex'lerin en az bu oranı 4 px içinde oturmalı


def available() -> tuple[bool, str]:
    """(kullanılabilir mi, değilse nedeni)."""
    if MODEL_SIZE not in _CFG or _CFG[MODEL_SIZE] is None:
        return False, f"desteklenmeyen NOSE3D_RDF_SIZE={MODEL_SIZE}"
    for f in (f"{MODEL_SIZE}.pth", "flame_assets.npz"):
        if not (ASSET_DIR / f).is_file():
            return False, f"{ASSET_DIR / f} yok (scripts/download_assets.md)"
    try:
        import timm  # noqa: F401
    except ImportError:
        return False, "timm kurulu değil (pip install timm)"
    return True, ""


class DenseNet:
    """Ağırlıkları bir kez yükler. Çıkarım: kırpılmış 512² görüntü → 5023 vertex için (xy, derinlik, log-varyanslar)."""

    def __init__(self, device: torch.device) -> None:
        from .rdf import RealDenseFace  # timm'e bağlı: tembel içe aktarma

        cfg = dict(_CFG[MODEL_SIZE], dino_pretrained=False, target_size=TARGET)
        self.device = device
        self.sc, self.sd = cfg["scale_coord"], cfg["scale_depth"]
        self.model = RealDenseFace(**cfg)
        self.model.load_state_dict(torch.load(ASSET_DIR / f"{MODEL_SIZE}.pth", map_location="cpu"))
        self.model.to(device).eval()
        self.model.build_inference_cache()
        a = np.load(ASSET_DIR / "flame_assets.npz")
        self.uv = torch.from_numpy(a["vertex_uvs"]).float().view(1, -1, 1, 2).to(device) * 2 - 1
        self.key = np.unique(a["vis_edges"].flatten())
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def _run(self, crop: np.ndarray):
        x = torch.from_numpy(crop).to(self.device).permute(2, 0, 1)[None].float() / 255
        coords, cvar, depth, dvar = self.model((x - self.mean) / self.std)
        coords = coords / self.sc * 0.5 + 0.5
        depth = depth / self.sd

        def g(t):
            return torch.nn.functional.grid_sample(t.float(), self.uv, mode="bilinear", align_corners=False).view(t.shape[1], -1).T.cpu().numpy()

        return g(coords), np.clip(g(cvar), -8, 3), g(depth), np.clip(g(dvar), -8, 3)

    def infer(self, rgb: np.ndarray, bbox: np.ndarray, refine: int = 1) -> dict:
        """bbox: yüzün kabaca (x0, y0, x1, y1) kutusu (MediaPipe). Ağ kendi kutusunu bir kez rafine eder."""
        H, W = rgb.shape[:2]
        for _ in range(refine + 1):
            b = _square(_enlarge(np.clip(np.asarray(bbox, np.float32), 0, [W, H, W, H]), ENLARGE))
            crop = _crop(rgb, b)
            co, cv, d, dv = self._run(crop)
            co = co.copy()
            co[:, 0] = co[:, 0] * (b[2] - b[0]) + b[0]
            co[:, 1] = co[:, 1] * (b[3] - b[1]) + b[1]
            k = co[self.key]
            bbox = np.array([k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()], np.float32)
        return {"xy": co.astype(np.float32), "xy_lv": cv[:, 0].astype(np.float32), "depth": d[:, 0].astype(np.float32),
                "depth_lv": dv[:, 0].astype(np.float32), "size": (H, W)}


def _enlarge(b, s):
    c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], np.float32)
    h = np.array([b[2] - b[0], b[3] - b[1]], np.float32) * s / 2
    return np.array([c[0] - h[0], c[1] - h[1], c[0] + h[0], c[1] + h[1]], np.float32)


def _square(b):
    size = int(round(max(b[2] - b[0], b[3] - b[1])))
    x0, y0 = int(round((b[0] + b[2]) / 2 - size / 2)), int(round((b[1] + b[3]) / 2 - size / 2))
    return np.array([x0, y0, x0 + size, y0 + size], np.int32)


def _crop(rgb, b):
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in b)
    pad = np.zeros((y1 - y0, x1 - x0, 3), rgb.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return cv2.resize(pad, (TARGET, TARGET), interpolation=cv2.INTER_LINEAR)


def _bbox(det) -> np.ndarray:
    p = det.points478[:, :2]
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], np.float32)


def solve(flame, outs: list[dict], init: list[dict], vis_edges_vertices: np.ndarray, steps=(STEPS_RIGID, STEPS_FULL),
          nshape: int = SHAPE_COMPS, nexp: int = EXP_COMPS, w_depth: float = W_DEPTH, w_local: float | None = None):
    """Çok görünümlü yoğun fit. outs: görünüm başına DenseNet.infer çıktısı; init: {rvec, txy, z, f} başlangıç.

    Dönüş: (V (5023,3) göz-orta çerçevesi, β (300,), kamera R/t/f listesi, görünüm başına ort. px hata, ek bilgi)."""
    dev, n = flame.device, len(outs)
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    xy = T(np.stack([o["xy"] for o in outs]))
    lv = T(np.stack([o["xy_lv"] for o in outs]))
    sizes = [tuple(int(v) for v in o["size"]) for o in outs]
    groups = sorted(set(sizes))
    gi = torch.tensor([groups.index(s) for s in sizes], device=dev)
    f0 = np.array([np.mean([i["f"] for i, s in zip(init, sizes) if s == g]) for g in groups])
    log_f = torch.nn.Parameter(T(np.log(f0)))
    log_f0 = log_f.detach().clone()
    beta = torch.nn.Parameter(torch.zeros(1, 300, device=dev))
    expc = torch.nn.Parameter(torch.zeros(n, 100, device=dev))
    rvec = torch.nn.Parameter(T(np.stack([i["rvec"] for i in init])))
    txy = torch.nn.Parameter(T(np.stack([i["txy"] for i in init])))
    log_z = torch.nn.Parameter(T(np.log([i["z"] for i in init])))
    c = T([[s[1] / 2, s[0] / 2] for s in sizes])
    flip = T(fit_mod.FLIP)
    wv = torch.exp(-(lv.clamp(-8, 3) + 8) / 2)  # düşük log-varyans → yüksek ağırlık
    fc = torch.as_tensor(np.asarray(flame.faces)).long().to(dev)
    span2 = (xy.amax(1) - xy.amin(1)).square().sum(-1)
    depth = T(np.stack([o["depth"] for o in outs])) if w_depth > 0 else None
    depth_var = depth.var(1).clamp_min(1e-8) if depth is not None else None

    w_local = W_LOCAL if w_local is None else w_local
    D = torch.nn.Parameter(torch.zeros(5023, 3, device=dev))  # yerel burun kayması (metre)
    lmask = torch.zeros(5023, 1, device=dev)
    nose_edges = mirror = None
    if w_local > 0 and getattr(flame, "masks", None) and "nose" in flame.masks:
        nose = np.asarray(flame.masks["nose"])
        fcn = np.asarray(flame.faces)
        inside = np.zeros(5023, bool); inside[nose] = True
        e = np.concatenate([fcn[:, [0, 1]], fcn[:, [1, 2]], fcn[:, [2, 0]]])
        border = np.unique(e[inside[e[:, 0]] != inside[e[:, 1]]].ravel())
        m = inside.copy(); m[border] = False  # sınır sabit: yüzle dikişsiz
        ring = np.unique(e[m[e[:, 0]] != m[e[:, 1]]].ravel())
        mval = m.astype(np.float32); mval[np.intersect1d(ring, np.flatnonzero(m))] = 0.5  # ikinci halka yarım
        lmask = T(mval[:, None])
        ne = e[inside[e[:, 0]] & inside[e[:, 1]]]
        nose_edges = torch.as_tensor(ne, device=dev).long()
        Tv = flame.v_template.detach().cpu().numpy().reshape(-1, 3)
        from scipy.spatial import cKDTree
        mirror = torch.as_tensor(nose[cKDTree(Tv[nose]).query(Tv[nose] * [-1, 1, 1])[1]], device=dev).long()
        nose_t = torch.as_tensor(nose, device=dev).long()

    def forward():
        b = beta.clone()
        b[:, nshape:] = 0
        e = expc.clone()
        e[:, nexp:] = 0
        V = flame(shape=b.expand(n, -1), expression=e)
        V = V - flame.eye_midpoint(V)[:, None] + (D * lmask)[None]
        R = flip @ fit_mod._rodrigues(rvec)
        t = torch.cat([txy, torch.exp(log_z)[:, None]], 1)
        Xc = torch.einsum("nij,npj->npi", R, V) + t[:, None]
        P = c[:, None] + torch.exp(log_f)[gi][:, None, None] * Xc[..., :2] / Xc[..., 2:3]
        return V, P, Xc, R, t

    def facing(Xc):  # yüz normali kameraya bakan vertex'ler (kendi kendini örtme dışında)
        a, b_, c_ = (Xc[:, fc[:, k]] for k in range(3))
        nf = torch.cross(b_ - a, c_ - a, dim=-1)
        nf = nf / (nf.norm(dim=-1, keepdim=True) + 1e-9)
        cen = (a + b_ + c_) / 3
        cosf = -(nf * cen / (cen.norm(dim=-1, keepdim=True) + 1e-9)).sum(-1)
        vn = torch.zeros(Xc.shape[:2], device=dev).index_add_(1, fc.reshape(-1), cosf.repeat_interleave(3, dim=1)) / 6.0
        return (vn > 0.15).float()

    def loss(use_vis=True):
        _, P, Xc, _, _ = forward()
        err2 = (P - xy).square().sum(-1)
        w = wv * (facing(Xc).detach() if use_vis else 1.0)
        with torch.no_grad():
            live = err2[w > 0]
            thr = torch.quantile(live.flatten()[:16_000_000], TRIM) if live.numel() else torch.tensor(float("inf"), device=dev)
        w = w * (err2.detach() <= thr).float()
        data = ((err2 * w).sum(1) / w.sum(1).clamp_min(1e-6) / span2).sum()
        reg = PRIOR_SHAPE * beta[:, :nshape].square().sum() + PRIOR_EXP * expc[:, :nexp].square().sum() + PRIOR_FOCAL * (log_f - log_f0).square().sum()
        if depth is not None:  # göreli derinlik: kamera z'sine görünüm başına ölçek+kayma (ağırlıklı en küçük kareler)
            z = Xc[..., 2]
            ws = w.sum(1, keepdim=True).clamp_min(1e-6)
            zm, dm = (w * z).sum(1, keepdim=True) / ws, (w * depth).sum(1, keepdim=True) / ws
            a = (w * (z - zm) * (depth - dm)).sum(1, keepdim=True) / (w * (z - zm).square()).sum(1, keepdim=True).clamp_min(1e-12)
            res = (depth - dm) - a * (z - zm)
            data = data + w_depth * ((w * res.square()).sum(1) / ws[:, 0] / depth_var).sum()
        if nose_edges is not None and D.requires_grad and D.abs().sum() > 0:
            Dm = D * lmask * 1000.0  # mm
            lap = (Dm[nose_edges[:, 0]] - Dm[nose_edges[:, 1]]).square().sum(-1).mean()
            mag = Dm[nose_t].square().sum(-1).mean()
            sym = (Dm[nose_t] - Dm[mirror] * torch.tensor([-1.0, 1.0, 1.0], device=dev)).square().sum(-1).mean()
            reg = reg + w_local * (lap + LOCAL_MAG * mag + LOCAL_SYM * sym)
        return data + reg, err2, w

    def stage(params, k):
        opt = torch.optim.Adam(params)
        for it in range(k):
            opt.zero_grad()
            L, _, _ = loss(use_vis=it > 10)
            L.backward()
            opt.step()

    t0 = time.perf_counter()
    stage([{"params": [rvec], "lr": 0.02}, {"params": [txy], "lr": 0.003}, {"params": [log_z], "lr": 0.02}, {"params": [log_f], "lr": 0.01}], steps[0])
    stage([{"params": [rvec], "lr": 0.005}, {"params": [txy], "lr": 0.001}, {"params": [log_z], "lr": 0.005}, {"params": [log_f], "lr": 0.003},
           {"params": [beta], "lr": 0.05}, {"params": [expc], "lr": 0.05}], steps[1])
    if nose_edges is not None:  # yerel burun aşaması: β, ifade ve kameralar sabit; yalnızca burun kayması
        with torch.no_grad():
            D.add_(1e-6)  # sıfırdan ayır (reg koşulu)
        stage([{"params": [D], "lr": 2e-4}], LOCAL_STEPS)
    with torch.no_grad():
        b = beta.clone()
        b[:, nshape:] = 0
        V = flame(shape=b)
        V = (V - flame.eye_midpoint(V)[:, None])[0] + D * lmask
        _, P, _, R, t = forward()
        _, err2, w = loss()
        px = [float(err2[i][w[i] > 0].sqrt().mean()) if (w[i] > 0).any() else float("inf") for i in range(n)]
        f_v = torch.exp(log_f)[gi]
    cams = [(R[i].cpu().numpy(), t[i].cpu().numpy(), float(f_v[i])) for i in range(n)]
    return V.cpu().numpy().astype(np.float64), b[0].cpu().numpy(), cams, px, {"secs": round(time.perf_counter() - t0, 1)}


_NET: dict[str, DenseNet] = {}


def _profile_init(net: "DenseNet", img: np.ndarray, V0: np.ndarray, focal: float | None):
    """MediaPipe'sız profil görünümü: tüm görüntü kutusundan ağ çıktısı + temel mesh ile PnP kamera. Olmazsa None."""
    H, W = img.shape[:2]
    o = net.infer(img, np.array([0, 0, W, H], np.float32), refine=3)  # ağ kutuyu kendisi yüze daraltır
    ok = o["xy_lv"] <= np.percentile(o["xy_lv"], 40)
    f = float(focal) if focal else 1.2 * max(H, W)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)
    found, rv, tv, inl = cv2.solvePnPRansac(np.ascontiguousarray(V0[ok]), np.ascontiguousarray(o["xy"][ok], dtype=np.float64), K, None,
                                           reprojectionError=4.0, iterationsCount=300)
    if not found or inl is None or len(inl) < PNP_MIN_INLIER * ok.sum() or float(tv.ravel()[2]) <= 0:
        log.warning("profil kamerası bulunamadı (inlier %s/%d)", 0 if inl is None else len(inl), ok.sum())
        return None, None
    R_cv = cv2.Rodrigues(rv)[0]
    return o, {"rvec": Rotation.from_matrix(fit_mod.FLIP @ R_cv).as_rotvec(), "txy": tv.ravel()[:2], "z": float(tv.ravel()[2]), "f": f}


def get_net(flame) -> DenseNet:
    key = str(flame.device)
    if key not in _NET:
        _NET[key] = DenseNet(flame.device)
    return _NET[key]


def refit(flame, dets: dict, images: dict, base) -> object | None:
    """Temel fit'in (fit.FitResult) yoğun-sinyalli iyileştirilmişi; kullanılamaz/şüpheliyse None (temel fit korunur).

    Görünümler: dets+images'ta bulunan DENSE_VIEWS ve video_ kareleri (temel fit kamerası olanlar). Başlangıç temel fit'in
    kamerasıdır."""
    ok, why = available()
    if not ok:
        log.warning("yoğun fit atlandı: %s", why)
        return None
    views = [v for v in list(DENSE_VIEWS) + sorted(k for k in dets if k.startswith(fit_mod.VIDEO_PREFIX))
             if v in dets and v in images and v in base.cameras]
    if "front" not in views or len(views) < 2:
        log.warning("yoğun fit atlandı: yeterli görünüm yok %s", views)
        return None
    t0 = time.perf_counter()
    net = get_net(flame)
    outs, init = [], []
    for v in views:
        o = net.infer(images[v], _bbox(dets[v]))
        outs.append(o)
        cam = base.cameras[v]
        init.append({"rvec": Rotation.from_matrix(fit_mod.FLIP @ cam.R).as_rotvec(), "txy": cam.t[:2], "z": float(cam.t[2]), "f": cam.focal})
    sizes = {v: tuple(images[v].shape[:2]) for v in views}
    if USE_PROFILES:  # MediaPipe'ın bulamadığı profil fotoğrafları (gerçek 90° sırt çizgisi burada)
        V0 = np.asarray(base.vertices, float)
        for v in PROFILE_VIEWS:
            if v in views or v not in images or images[v] is None:
                continue
            same = [base.cameras[u].focal for u in views if u in base.cameras and sizes[u] == tuple(images[v].shape[:2])]
            o, ini = _profile_init(net, images[v], V0, same[0] if same else None)
            if o is not None:
                views.append(v); outs.append(o); init.append(ini); sizes[v] = tuple(images[v].shape[:2])
                log.info("yoğun fit: %s profili eklendi (MediaPipe'sız, PnP kamera)", v)
    t_inf = time.perf_counter() - t0
    V, beta, cams, px, info = solve(flame, outs, init, net.key)
    face_w = float(np.median([np.ptp(dets[v].points478[:, 0]) for v in views if v in dets]))
    if not np.isfinite(V).all() or np.linalg.norm(beta[:SHAPE_COMPS]) > MAX_BETA_NORM or float(np.mean(px)) > MAX_PX_FRAC * face_w:
        log.warning("yoğun fit reddedildi (|β|=%.1f, px=%.1f, yüz=%.0f px): temel fit korunuyor", np.linalg.norm(beta[:SHAPE_COMPS]), np.mean(px), face_w)
        return None
    cameras = {v: fit_mod.Camera(R, t, f, sizes[v]) for v, (R, t, f) in zip(views, cams)}
    cameras = {**{v: c for v, c in base.cameras.items() if v not in cameras}, **cameras}  # fit'e girmeyen görünümler temel kamerada kalır
    eyes = None
    if getattr(flame, "masks", None):
        eyes = np.stack([V[flame.masks[k]].mean(0) for k in ("left_eyeball", "right_eyeball")])
    log.info("yoğun fit: %d görünüm, çıkarım %.1f sn, fit %.1f sn, px %s", len(views), t_inf, info["secs"], [round(p, 1) for p in px])
    return fit_mod.FitResult(
        vertices=V, shape=beta, cameras=cameras, loss_history=[], px_error={v: p for v, p in zip(views, px)},
        steps_ms={"dense_infer": round(t_inf * 1000), "dense_fit": round(info["secs"] * 1000)}, eye_centers=eyes,
    )
