"""Burun iyileştirme: burun bandında vertex ofsetleri δ (sert 6 mm sınırlı) + gelecekte profil kaybı.

Sahibi: A

DURUM (5 Ara 2026): kişiye özgü burun iyileştirmesi henüz DOĞRULANMADI → refine_nose landmark fit'ini
değişmeden döndürür (profil görünümü olsa da olmasa da). Sentetik doğrulamada (3 kişi, β ile ifade
edilemeyen burun tümsekleri) denenip bırakılanlar — hepsi ortalama burun hatasını artırdı:
  - ±45° görüntü kenarı (Canny) konturu: 5.19 → 5.10…6.15 mm, kişiye göre kötüleşiyor
  - MediaPipe 478 3B nokta ipucu (benzerlik hizalama + Huber nokta-düzlem): 5.19 → 5.89 mm, 3/3 kötü
  - ±90° profil siluet (selfie segmenter + poz fit + chamfer): 5.19 → 5.43 mm, 2/3 kötü
  - MediaPipe burun noktalarının YALNIZCA 2B konumu, fit kameralarıyla çok görünümlü üçgenleme (DLT + Gauss-Newton,
    görünürlük ışın testi, ≥ 2 görünüm, izdüşüm < %1.5 yüz) + ön ışınla yüzey yazışması + Huber, bu δ motoru:
    sentetik 5 kişi 4.29 → 4.51…6.22 mm (veri ağırlığına göre), 4–5/5 kötü; üçgenlenen noktalar gerçek yüzeye fit
    yüzeyinden daha yakın DEĞİL (medyan 1.7–3.7 vs 1.7–3.1 mm). Gerçek held-out (p01/p03 ±55–63° görünümde MP burun
    noktaları) 3/4 görünümde iyileşir (ör. 5.2 → 2.7 mm) ama bu MP'nin kendisiyle tutarlılığıdır; renderlarda burun
    geriye itilip sırt düzleşiyor (fotoğraflardan uzaklaşıyor). Kullanılan 70 MP indeksi (ön ışını 4 kişinin 4/4 veya
    3/4'ünde FLAME burnuna düşen): 1 3 4 5 6 19 20 44 45 47 51 59 79 94 114 115 122 125 126 131 134 141 166 174 188
    195 196 197 198 209 217 218 220 236 237 238 239 241 242 248 250 274 275 277 281 289 309 343 344 351 354 355 360
    363 370 392 399 412 419 420 429 437 438 440 456 457 458 459 461 462.
Bulgu: landmark fit'inin burun hatası çoğunlukla YERLEŞİM (gözlere göre ~3.5 mm yukarı, ~5 mm önde);
burnun kendi şekil hatası küçük (0.9–2.6 mm). Ayrıntılar: A'nın raporu / a-fitting commit mesajı.

ETKİN (5 Ara 2026): sabit kanat genişliği önceli — refine_nose, alar_flare aracını +1 mm uygular
(NOSE3D_ALAR_FLARE_MM, varsayılan 1.0; 0 → kapalı). Ava256 gerçek değerli benchmark'ı (tools/benchmark_nose.py,
16 denek): kanat genişliği hatası denek başına GT'nin FLAME ortalamasından uzaklığıyla güçlü ters ilişkili
(r ≈ −0.9; şekil önceli ortalamaya çekiyor). Bu yüzden asıl düzeltme fit'te (fit.py NOSE3D_FIT_PRESET=ava256:
zayıf önceli + yüksek burun ağırlığı); sabit kaydırma kitleye bağlı olduğundan CV'de hâlâ yardım eden en küçük
değer kaldı: kanat |hata| 5.4 → 4.5 mm, kötüleşen 1/16 (eski +2: daha çok kayma, kitle farkına daha duyarlı).
Denenip bırakılanlar: alar_base_width (alare noktalarını oynatmıyor) ve fotoğraftan kişiye özgü oran
(ön fotoğraf kanat kenarı / iç göz köşesi; ham hedefler +2…+13 mm, ZUE409'da ters yön — güvenilmez).

Bu modülde kalan: ortak δ motoru (burun + 10 mm halka, Laplasyen, zayıf ayna simetrisi, her adımdan
sonra ‖δ‖ ≤ 6 mm izdüşümü). Yeni bir veri terimi doğrulamayı geçince buraya bağlanır.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)

PROFILE_VIEWS = ("right90", "left90")
RING_M = 0.010  # burun maskesi etrafındaki geçiş halkası
CAP_M = 0.006  # ‖δ‖ sert üst sınırı
W_LAP, W_SYM = 2e4, 1e3
ALAR_FLARE_MM = float(os.environ.get("NOSE3D_ALAR_FLARE_MM", "1.0"))  # sabit kanat genişliği önceli; 0 → kapalı
# Burun "ortalamadan uzaklaştırma" (de-shrinkage): fit burnu FLAME ortalamasına çekiyor (Ava256: kanat/uzunluk
# farkının ~yarısı, uç çıkıklığının ~hiçbiri korunuyor). Bantta (fit − hizalı ortalama) farkı k ile çarpılır.
# NOSE3D_NOSE_DESHRINK = k (1 → kapalı); NOSE3D_NOSE_DESHRINK_X = yanal (x, genişlik) bileşen için ayrı k (boş → k).
_KX_ENV = os.environ.get("NOSE3D_NOSE_DESHRINK_X", "")
DESHRINK_K = float(os.environ.get("NOSE3D_NOSE_DESHRINK", "1.0"))
DESHRINK_KX = float(_KX_ENV) if _KX_ENV else None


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


# ----------------------------------------------------------------------------- burun kanadı genişliği (ön fotoğraf)
# MediaPipe kanat noktaları (iki yan birlikte; görüntüde en soldaki/sağdaki seçilir) ve iç göz köşeleri.
ALAR_MP = (48, 49, 64, 98, 102, 115, 129, 219, 235, 240, 278, 279, 294, 327, 331, 344, 358, 439, 455, 460)
EYE_INNER_MP = (133, 362)
EDGE_WIN = 0.15  # kenar arama penceresi: kanat yarı genişliğinin oranı (her iki yöne)


def photo_alar_ratio(image: np.ndarray, points478: np.ndarray) -> dict:
    """Ön fotoğrafta kanat genişliği / iç göz köşeleri arası (px/px).

    En dıştaki MP kanat noktaları, aynı satırda (±2 satır ortalaması) küçük pencerede en güçlü yatay kenara
    (|∂I/∂x|, σ=1.5 px bulanık gri) kaydırılır. Yalnızca 2B görüntü konumları; MP derinliği kullanılmaz.
    """
    import cv2

    p = np.asarray(points478, dtype=np.float64)
    c = p[list(ALAR_MP)]
    left, right = c[c[:, 0].argmin()], c[c[:, 0].argmax()]
    y = int(round((left[1] + right[1]) / 2))
    gray = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    H, W = gray.shape
    rows = gx[max(y - 2, 0):min(y + 3, H)].mean(0)
    win = max(3, int(EDGE_WIN * (right[0] - left[0]) / 2))
    xs = []
    for x0 in (left[0], right[0]):
        a, b = max(int(x0) - win, 0), min(int(x0) + win + 1, W)
        xs.append(a + int(rows[a:b].argmax()))
    iod = float(np.linalg.norm(p[EYE_INNER_MP[0]] - p[EYE_INNER_MP[1]]))
    width = float(xs[1] - xs[0])
    return {"ratio": width / iod, "width_px": width, "iod_px": iod, "mp_ratio": float(right[0] - left[0]) / iod,
            "edge_x": xs, "mp_x": [float(left[0]), float(right[0])], "y": y}


def mesh_alar_ratio(flame, V: np.ndarray, cam) -> float:
    """Aynı oran mesh'te: ön kamerayla izdüşümde alare_l–alare_r (x) / iç göz köşeleri (FLAME gömülü MP 133/362)."""
    from app.nose_regions import load_anchors

    A = load_anchors()["anchors"]
    with torch.no_grad():
        L = flame.landmarks(torch.as_tensor(V, dtype=torch.float32, device=flame.device)[None])[0].cpu().numpy()
    pos = {int(m): i for i, m in enumerate(flame.mp_landmark_indices)}
    eye = cam.project(L[[pos[EYE_INNER_MP[0]], pos[EYE_INNER_MP[1]]]].astype(np.float64))
    al = cam.project(V[[A["alare_l"], A["alare_r"]]])
    return float(abs(al[0, 0] - al[1, 0]) / np.linalg.norm(eye[0] - eye[1]))


def width_from_photo(flame, V: np.ndarray, cam, image: np.ndarray, points478: np.ndarray,
                     tool: str = "alar_base_width", regions: dict | None = None,
                     report: dict | None = None) -> np.ndarray:
    """Mesh'in kanat oranını fotoğrafınkine eşitleyen araç değeri (araç aralığına sınırlı) uygulanır.

    Araç yer değiştirmesi doğrusal → iki değerlendirmeyle (0 ve 1 mm) sekant tek adımda çözer.
    """
    from app.nose_regions import TOOLS, apply_tools, build_nose_regions

    spec = next(t for t in TOOLS if t.id == tool)
    regions = regions or build_nose_regions(V, np.asarray(flame.faces))
    ph = photo_alar_ratio(image, points478)
    r0 = mesh_alar_ratio(flame, V, cam)
    r1 = mesh_alar_ratio(flame, apply_tools(V, regions, {tool: 1.0}), cam)
    raw = (ph["ratio"] - r0) / (r1 - r0) if abs(r1 - r0) > 1e-9 else 0.0
    value = float(np.clip(raw, spec.min, spec.max))
    out = apply_tools(V, regions, {tool: value}) if value else np.asarray(V, dtype=np.float64)
    if report is not None:
        report.update(tool=tool, value_mm=value, raw_mm=float(raw), photo_ratio=ph["ratio"], mp_ratio=ph["mp_ratio"],
                      mesh_ratio_before=r0, mesh_ratio_after=mesh_alar_ratio(flame, out, cam), photo=ph)
    return out


def metric_mm_to_fit(fit_result, dets: dict | None) -> float:
    """Gerçek 1 mm'nin fit çerçevesindeki karşılığı (mm). main.py ile aynı iris ölçeği; yoksa 1 (fit ≈ metrik, %3)."""
    from app import scale

    eyes = getattr(fit_result, "eye_centers", None)
    if dets is None or "front" not in dets or eyes is None:
        return 1.0
    try:
        est = scale.estimate_scale(dets["front"].points478, float(np.linalg.norm(eyes[0] - eyes[1])))
        return 1.0 / est.scale
    except (ValueError, AttributeError):
        return 1.0


def apply_alar_width_prior(flame, V: np.ndarray, mm_to_fit: float = 1.0, value_mm: float | None = None,
                           report: dict | None = None) -> np.ndarray:
    """alar_flare aracını sabit değerle uygular (nose_regions ile aynı bölge/ağırlıklar; toplam genişlik = değer)."""
    from app.nose_regions import TOOLS, apply_tools, build_nose_regions

    value = ALAR_FLARE_MM if value_mm is None else value_mm
    spec = next(t for t in TOOLS if t.id == "alar_flare")
    value = float(np.clip(value, spec.min, spec.max))
    if not value:
        return np.asarray(V, dtype=np.float64)
    regions = build_nose_regions(V, np.asarray(flame.faces))
    out = apply_tools(V, regions, {"alar_flare": value * mm_to_fit})
    if report is not None:
        report.update(alar_flare_mm=value, alar_flare_fit_units=value * mm_to_fit)
    return out


_MEAN: dict = {}


def mean_head(flame) -> np.ndarray:
    """FLAME ortalama şekli (β = 0), fit ile aynı çerçeve: sıfır poz, orijin göz ortası, metre."""
    key = id(flame)
    if key not in _MEAN:
        with torch.no_grad():
            M = flame()
            _MEAN[key] = (M - flame.eye_midpoint(M)[:, None])[0].cpu().numpy().astype(np.float64)
    return _MEAN[key]


def _similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """dst ≈ s·R·src + t (Umeyama)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = float((sig * np.diag(E)).sum() / S.var(0).sum())
    return s, R, mu_d - s * R @ mu_s


def deshrink_nose(flame, V: np.ndarray, k: float, kx: float | None = None, band: NoseBand | None = None,
                  report: dict | None = None) -> np.ndarray:
    """Burun bandında V' = V + w·(k−1)·D, D = V − hizalı ortalama (yanal x bileşeni kx ile). ‖ek‖ ≤ CAP_M.

    Ortalama kafa, burun DIŞI yüze benzerlik dönüşümüyle hizalanır → D yalnızca burnun kendi şekil farkıdır
    (kafa boyutu/yerleşimi değil). w: NoseBand ağırlığı (burunda 1, 10 mm halkada yumuşakça 0'a).
    """
    kx = k if kx is None else kx
    V = np.asarray(V, dtype=np.float64)
    if k == 1.0 and kx == 1.0:
        return V
    nose = np.asarray(flame.masks["nose"])
    ref = np.setdiff1d(np.asarray(flame.masks["face"]), nose)
    s, R, t = _similarity(mean_head(flame)[ref], V[ref])
    M = s * mean_head(flame) @ R.T + t
    band = band or NoseBand(flame, V, nose)
    D = V[band.idx] - M[band.idx]
    add = band.w[:, None] * D * np.array([kx - 1.0, k - 1.0, k - 1.0])
    n = np.linalg.norm(add, axis=1)
    add *= np.minimum(1.0, CAP_M / (n + 1e-12))[:, None]  # mevcut 6 mm sert sınır
    out = V.copy()
    out[band.idx] += add
    if report is not None:
        report.update(deshrink_k=k, deshrink_kx=kx, deshrink_max_mm=float(np.linalg.norm(add, axis=1).max() * 1000),
                      deshrink_capped=int((n > CAP_M).sum()))
    return out


def refine_nose(flame, fit_result, images: dict, nose_mask: np.ndarray, dets: dict | None = None,
                debug_dir: Path | None = None, report: dict | None = None) -> np.ndarray:
    """Burun iyileştirme giriş noktası (main.py "nose" adımı).

    Doğrulanmış tek adım: sabit kanat genişliği önceli (alar_flare +ALAR_FLARE_MM, Ava256 kapısı). Kişiye özgü
    veri terimi yok (bkz. modül başı); report["reason"]: "no_profile_view" veya "not_validated".

    Args:
        flame: `FlameModel`.
        fit_result: `fit.FitResult`.
        images: görünüm → HxWx3 RGB / yol (right90, left90 profil olarak tanınır; video karesi de olabilir).
        nose_mask: burun vertex indeksleri.
        dets: görünüm → `landmarks.Detection` (ön görünüm iris ölçeği için).
        debug_dir: kullanılmıyor.

    Returns:
        (5023, 3) vertex'ler (fit çerçevesi, metre).
    """
    V0 = np.asarray(fit_result.vertices, dtype=np.float64)
    has_profile = any(images.get(v) is not None for v in PROFILE_VIEWS)
    reason = "not_validated" if has_profile else "no_profile_view"
    rep: dict = {"skipped": True, "reason": reason}
    V = deshrink_nose(flame, V0, DESHRINK_K, DESHRINK_KX, report=rep)
    if ALAR_FLARE_MM:
        V = apply_alar_width_prior(flame, V, metric_mm_to_fit(fit_result, dets), report=rep)
    log.info("nose_refine: de-shrink k=%.2f kx=%s; kanat önceli alar_flare %+.1f mm", DESHRINK_K,
             DESHRINK_KX if DESHRINK_KX is not None else "k", ALAR_FLARE_MM)
    if report is not None:
        report.update(rep)
    return V
