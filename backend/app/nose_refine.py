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

Bu modülde kalan: ortak δ motoru (burun + 10 mm halka, Laplasyen, zayıf ayna simetrisi, her adımdan
sonra ‖δ‖ ≤ 6 mm izdüşümü). Yeni bir veri terimi doğrulamayı geçince buraya bağlanır.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)

PROFILE_VIEWS = ("right90", "left90")
RING_M = 0.010  # burun maskesi etrafındaki geçiş halkası
CAP_M = 0.006  # ‖δ‖ sert üst sınırı
W_LAP, W_SYM = 2e4, 1e3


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


def refine_nose(flame, fit_result, images: dict, nose_mask: np.ndarray, dets: dict | None = None,
                debug_dir: Path | None = None, report: dict | None = None) -> np.ndarray:
    """Burun iyileştirme giriş noktası (main.py "nose" adımı).

    Şu an doğrulanmış bir veri terimi yok → her durumda fit_result.vertices DEĞİŞMEDEN döner.
    report verilirse nedeni yazılır: "no_profile_view" (right90/left90 yok) veya "not_validated".

    Args:
        flame: `FlameModel`.
        fit_result: `fit.FitResult`.
        images: görünüm → HxWx3 RGB / yol (right90, left90 profil olarak tanınır; video karesi de olabilir).
        nose_mask: burun vertex indeksleri.
        dets, debug_dir: gelecekteki veri terimi için (şimdi kullanılmıyor).

    Returns:
        (5023, 3) vertex'ler (metre).
    """
    V0 = np.asarray(fit_result.vertices, dtype=np.float64)
    has_profile = any(images.get(v) is not None for v in PROFILE_VIEWS)
    reason = "not_validated" if has_profile else "no_profile_view"
    log.info("nose_refine: atlandı (%s) → landmark fit'i değişmeden döner", reason)
    if report is not None:
        report.update({"skipped": True, "reason": reason})
    return V0
