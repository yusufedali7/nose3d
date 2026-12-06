"""Burun iyileştirme: FLAME burun maskesinde vertex ofsetleri + kontur (siluet) kaybı.

Sahibi: A

Burnu kişiye özgü yapan adım (plan §3.1 ★). Diferansiyellenebilir rasterizer gerekmez:
  - Mesh tarafı: her görünümde burun bölgesinin örtme konturu = bir yüzü kameraya bakan, komşusu
    bakmayan kenarlar. Kenarlar her adımda yeniden seçilir; nokta konumları δ'ya göre türevlenir.
    Yalnızca DIŞ PROFİL kullanılır: her görüntü satırında burnun baktığı yöndeki en dış nokta
    (sırt + uç); burun deliği / iç konturlar böylece elenir.
  - Fotoğraf tarafı: ±45°'de burun konturu arka planla değil uzak yanakla sınırdır → segmentasyon
    yerine görüntü kenarları (Canny). Başlangıç profiline yakın bantta satır başına en dış kenar
    pikseli tutulur; uzaklık dönüşümü (DT) kırpılarak (τ) sağlam chamfer kaybı olur.
  - Bilinmeyen: burun maskesi + 10 mm geçiş halkasında vertex ofsetleri δ (halkada (1-(d/r)²)² ağırlık).
  - Kayıp: kontur chamfer + burun landmark'ları (fit kameralarıyla) + Laplasyen pürüzsüzlük
    + ayna simetrisi (zayıf) + ‖δ‖ > 6 mm cezası. Kameralar ve β sabit.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fnn

log = logging.getLogger(__name__)

RING_M = 0.010  # geçiş halkası yarıçapı
CAP_M = 0.006  # ‖δ‖ üst sınırı (yumuşak)
BAND_PX = 0.012  # kenar arama bandı, görüntü uzun kenarının oranı (2048 px → ~25 px)
TAU_PX = 0.010  # chamfer kırpma, uzun kenar oranı (2048 px → ~20 px)
STEPS = 150
LR = 2e-4  # metre
W_CONTOUR, W_LMK, W_LAP, W_SYM, W_CAP = 1.0, 1.0, 2e4, 1e3, 1e4
VIEWS = ("right45", "left45", "right90", "left90")  # kontur yalnızca yan görünümlerde


def extract_silhouette(image: np.ndarray, view: str) -> np.ndarray:
    """Görüntü kenar haritası (HxW bool, Canny). ±45°'de burun konturu yanakla sınır olduğundan
    arka plan siluetinden çok iç kenarlar gerekir; yön/bant filtresi `_photo_edges` içinde yapılır."""
    import cv2

    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    s = max(1.0, max(image.shape[:2]) / 1024)
    g = cv2.GaussianBlur(g, (0, 0), 1.5 * s)
    med = float(np.median(g))
    return cv2.Canny(g, 0.5 * med * 0.33, med * 0.33 * 1.0 + 20) > 0


class _Region:
    """Burun + halka vertex'leri, ağırlıklar, komşuluk, kenar→yüz eşlemesi, ayna çiftleri."""

    def __init__(self, flame, V0: np.ndarray, nose_mask: np.ndarray) -> None:
        from scipy.spatial import cKDTree

        nose = np.asarray(nose_mask)
        tree = cKDTree(V0[nose])
        d, _ = tree.query(V0)
        region = np.where(d < RING_M)[0]
        w = np.clip(1 - (d[region] / RING_M) ** 2, 0, 1) ** 2
        w[np.isin(region, nose)] = 1.0
        self.idx, self.w = region, w
        self.core = np.isin(region, nose)
        pos = -np.ones(len(V0), dtype=np.int64)
        pos[region] = np.arange(len(region))
        faces = flame.faces
        fr = faces[np.isin(faces, region).all(1)]  # tamamen bölgedeki yüzler
        # Laplasyen komşuluk (bölge içi)
        e = np.concatenate([fr[:, [0, 1]], fr[:, [1, 2]], fr[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        self.lap_i, self.lap_j = pos[e[:, 0]], pos[e[:, 1]]
        # Kontur adayları: iki komşu yüzü olan, en az bir ucu burun çekirdeğinde olan kenarlar
        fa = faces[np.isin(faces, nose).any(1)]
        fid = np.where(np.isin(faces, nose).any(1))[0]
        edge_faces: dict[tuple[int, int], list[int]] = {}
        for f_i, f in zip(fid, fa):
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edge_faces.setdefault((min(a, b), max(a, b)), []).append(f_i)
        pairs = [(k, v) for k, v in edge_faces.items() if len(v) == 2]
        self.cedges = np.array([k for k, _ in pairs])
        self.cfaces = np.array([v for _, v in pairs])
        # Ayna çifti: (x, y, z) ↔ (−x, y, z), yalnızca bölge içinde ve 1.5 mm'den yakınsa
        mt = cKDTree(V0[region])
        dm, jm = mt.query(V0[region] * np.array([-1, 1, 1]))
        ok = dm < 0.0015
        self.mir_i, self.mir_j = np.arange(len(region))[ok], jm[ok]


def _outer_per_row(xy: np.ndarray, side: float, bin_px: float) -> np.ndarray:
    """Her görüntü satırı (bin) için burnun baktığı yönde en dıştaki noktanın indeksi.

    Burun profili (sırt + uç) uzak yanağa karşı örtme konturudur; burun deliği / iç konturlar elenir.
    side: +1 burun görüntünün sağına bakıyorsa (yaw>0), −1 soluna.
    """
    rows = np.floor(xy[:, 1] / bin_px).astype(np.int64)
    order = np.lexsort((-side * xy[:, 0], rows))
    first = np.ones(len(order), bool)
    first[1:] = rows[order][1:] != rows[order][:-1]
    return order[first]


def _contour_points(V: torch.Tensor, cam: dict, reg: _Region, faces_t: torch.Tensor, n_samples: int = 5):
    """Kontur kenarlarından örneklenen 3B noktalar (P, 3) ve 2B izdüşümleri (P, 2)."""
    R, t, f, c = cam["R"], cam["t"], cam["f"], cam["c"]
    Xc = V @ R.T + t
    tri = Xc[faces_t[reg.cf_t.flatten()]].view(-1, 2, 3, 3)  # (E, 2 yüz, 3 vertex, 3)
    n = torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1)
    facing = (n * tri.mean(2)).sum(-1) < 0  # (E, 2)
    sil = facing[:, 0] ^ facing[:, 1]
    e = reg.ce_t[sil]
    if len(e) == 0:
        return None, None
    s = torch.linspace(0, 1, n_samples, device=V.device)[None, :, None]
    P = (Xc[e[:, 0]][:, None] * (1 - s) + Xc[e[:, 1]][:, None] * s).reshape(-1, 3)
    uv = c + f * P[:, :2] / P[:, 2:3]
    keep = _outer_per_row(uv.detach().cpu().numpy(), cam["side"], cam["bin"])
    keep = torch.as_tensor(keep, device=V.device)
    return P[keep], uv[keep]


def _photo_edges(image: np.ndarray, uv0: np.ndarray, side: float, bin_px: float, view: str):
    """Başlangıç profili etrafındaki bantta, satır başına burun yönündeki en dış kenar pikseli
    → kırpılmış uzaklık dönüşümü (DT) haritası."""
    import cv2
    from scipy.spatial import cKDTree

    H, W = image.shape[:2]
    L = max(H, W)
    band, tau = BAND_PX * L, TAU_PX * L
    edges = extract_silhouette(image, view)
    ys, xs = np.nonzero(edges)
    d, _ = cKDTree(uv0).query(np.stack([xs, ys], 1), distance_upper_bound=band)
    near = np.isfinite(d) & (ys >= uv0[:, 1].min() - bin_px) & (ys <= uv0[:, 1].max() + bin_px)
    xs, ys = xs[near], ys[near]
    # profil normalleri (satıra göre sıralı eğri, sonlu fark) ile kenar gradyanı aynı yönde olmalı
    q = uv0[np.argsort(uv0[:, 1])]
    tang = np.gradient(q, axis=0)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    _, j = cKDTree(q).query(np.stack([xs, ys], 1))
    g = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5 * max(1.0, L / 1024))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    grad = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    grad /= np.linalg.norm(grad, axis=1, keepdims=True) + 1e-6
    keep = np.abs((grad * nrm[j]).sum(1)) > np.cos(np.radians(30))
    mask = np.zeros((H, W), np.uint8)
    mask[ys[keep], xs[keep]] = 1
    dt = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 5)
    return np.minimum(dt, tau).astype(np.float32), mask.astype(bool), tau


def refine_nose(flame, fit_result, images: dict[str, np.ndarray], nose_mask: np.ndarray,
                dets: dict | None = None, debug_dir: Path | None = None, report: dict | None = None) -> np.ndarray:
    """Burun bölgesindeki vertex'leri yan görünümlerdeki burun konturlarına oturtur.

    Args:
        flame: `FlameModel`.
        fit_result: `fit.FitResult` (vertices normalize çerçevede, cameras OpenCV).
        images: görünüm → HxWx3 RGB.
        nose_mask: burun vertex indeksleri (FLAME maskesi).
        dets: görünüm → `landmarks.Detection` (varsa burun landmark terimi eklenir).
        debug_dir: verilirse `<görünüm>_nose_before_after.png` yazılır.
        report: verilirse kontur hataları (px) ve süreler yazılır.

    Returns:
        (5023, 3) güncellenmiş vertex'ler (metre).
    """
    t_start = time.perf_counter()
    dev = flame.device
    V0np = np.asarray(fit_result.vertices, dtype=np.float64)
    reg = _Region(flame, V0np, nose_mask)
    reg.ce_t = torch.as_tensor(reg.cedges, device=dev)
    reg.cf_t = torch.as_tensor(reg.cfaces, device=dev)
    faces_t = torch.as_tensor(flame.faces, device=dev)
    V0 = torch.as_tensor(V0np, dtype=torch.float32, device=dev)
    idx = torch.as_tensor(reg.idx, device=dev)
    w = torch.as_tensor(reg.w, dtype=torch.float32, device=dev)[:, None]

    views = [v for v in VIEWS if v in images and v in fit_result.cameras]
    cams, dts, taus, edge_masks, uv_before = {}, {}, {}, {}, {}
    for v in views:
        cam = fit_result.cameras[v]
        H, W = cam.image_size
        cams[v] = {
            "R": torch.as_tensor(cam.R, dtype=torch.float32, device=dev),
            "t": torch.as_tensor(cam.t, dtype=torch.float32, device=dev),
            "f": float(cam.focal),
            "c": torch.tensor([W / 2, H / 2], dtype=torch.float32, device=dev),
            "size": (H, W),
            "side": 1.0 if np.arctan2(cam.R[0, 2], -cam.R[2, 2]) > 0 else -1.0,  # yaw işareti
            "bin": max(1.0, 0.002 * max(H, W)),
        }
        with torch.no_grad():
            _, uv = _contour_points(V0, cams[v], reg, faces_t)
        if uv is None:
            continue
        uv_np = uv.cpu().numpy()
        uv_before[v] = uv_np
        dt, em, tau = _photo_edges(images[v], uv_np, cams[v]["side"], cams[v]["bin"], v)
        dts[v] = torch.as_tensor(dt, device=dev)[None, None]
        taus[v], edge_masks[v] = tau, em
    views = list(dts)
    if not views:
        log.warning("nose_refine: kontur görünümü yok, atlanıyor")
        return V0np

    # Burun landmark terimi (fit ile aynı normalizasyon)
    lmk_terms = []
    if dets:
        from app.fit import landmark_weights, visible_mask

        lw = landmark_weights(flame)
        nose_l = lw >= 3.0
        for v, d in dets.items():
            if v not in fit_result.cameras:
                continue
            cam = fit_result.cameras[v]
            vis = visible_mask(flame, np.degrees(np.arctan2(cam.R[0, 2], -cam.R[2, 2]))) & nose_l
            if vis.sum() == 0:
                continue
            p = d.points105
            size2 = float(np.square(np.linalg.norm(p.max(0) - p.min(0))))
            H, W = cam.image_size
            lmk_terms.append((torch.as_tensor(cam.R, dtype=torch.float32, device=dev),
                              torch.as_tensor(cam.t, dtype=torch.float32, device=dev), float(cam.focal),
                              torch.tensor([W / 2, H / 2], dtype=torch.float32, device=dev),
                              torch.as_tensor(p[vis], dtype=torch.float32, device=dev),
                              torch.as_tensor(np.where(vis)[0], device=dev), size2))

    delta = torch.zeros(len(reg.idx), 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=LR)
    lap_i, lap_j = torch.as_tensor(reg.lap_i, device=dev), torch.as_tensor(reg.lap_j, device=dev)
    mir_i, mir_j = torch.as_tensor(reg.mir_i, device=dev), torch.as_tensor(reg.mir_j, device=dev)
    flipx = torch.tensor([-1.0, 1.0, 1.0], device=dev)

    def contour_loss(V):
        total, per = 0.0, {}
        for v in views:
            _, uv = _contour_points(V, cams[v], reg, faces_t)
            if uv is None:
                continue
            H, W = cams[v]["size"]
            grid = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], 1)[None, None]
            dist = Fnn.grid_sample(dts[v], grid, align_corners=True, padding_mode="border")[0, 0, 0]
            per[v] = dist
            total = total + (dist / taus[v]).square().mean()
        return total, per

    hist = []
    for _ in range(STEPS):
        opt.zero_grad()
        D = delta * w
        V = V0.index_add(0, idx, D)
        lc, _ = contour_loss(V)
        loss = W_CONTOUR * lc
        if lmk_terms:
            L = flame.landmarks(V[None])[0]
            for R, t, f, c, tgt, li, size2 in lmk_terms:
                Xc = L[li] @ R.T + t
                uv = c + f * Xc[:, :2] / Xc[:, 2:3]
                loss = loss + W_LMK * (uv - tgt).square().sum(-1).mean() / size2
        lap = torch.zeros_like(D).index_add(0, lap_i, D[lap_j] - D[lap_i]).index_add(0, lap_j, D[lap_i] - D[lap_j])
        loss = loss + W_LAP * lap.square().sum(-1).mean()
        loss = loss + W_SYM * (D[mir_i] - D[mir_j] * flipx).square().sum(-1).mean()
        loss = loss + W_CAP * Fnn.relu(D.norm(dim=-1) - CAP_M).square().mean()
        loss.backward()
        opt.step()
        hist.append(loss.item())

    with torch.no_grad():
        V = V0.index_add(0, idx, delta * w)
        _, per_after = contour_loss(V)
        _, per_before = contour_loss(V0)
    out = V.cpu().numpy().astype(np.float64)
    ms = round((time.perf_counter() - t_start) * 1000)
    dmm = 1000 * np.linalg.norm(out - V0np, axis=1)
    info = {
        "ms": ms,
        "contour_px_before": {v: float(per_before[v].mean()) for v in per_before},
        "contour_px_after": {v: float(per_after[v].mean()) for v in per_after},
        "max_offset_mm": float(dmm.max()),
        "mean_offset_nose_mm": float(dmm[np.asarray(nose_mask)].mean()),
        "loss": [hist[0], hist[-1]],
    }
    log.info("nose_refine: %d ms, kontur px %s → %s, maks ofset %.2f mm", ms,
             {k: round(x, 1) for k, x in info["contour_px_before"].items()},
             {k: round(x, 1) for k, x in info["contour_px_after"].items()}, info["max_offset_mm"])
    if report is not None:
        report.update(info)
    if debug_dir is not None:
        with torch.no_grad():
            for v in views:
                _, uv_a = _contour_points(V, cams[v], reg, faces_t)
                save_nose_overlay(images[v], edge_masks[v], uv_before[v], uv_a.cpu().numpy(),
                                  Path(debug_dir) / f"{v}_nose_before_after.png",
                                  info["contour_px_before"].get(v), info["contour_px_after"].get(v))
    return out


def save_nose_overlay(image, edge_mask, uv_before, uv_after, out_path: Path, err_b=None, err_a=None) -> None:
    """Burun kırpması, yan yana: ÖNCE (kırmızı profil) | SONRA (yeşil profil); sarı = hedef foto kenarları."""
    import cv2

    pts = np.concatenate([uv_before, uv_after])
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    m = int(0.6 * max(x1 - x0, y1 - y0)) + 20
    H, W = image.shape[:2]
    x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    crop = np.ascontiguousarray(image[y0:y1, x0:x1, ::-1]).copy()
    crop[edge_mask[y0:y1, x0:x1]] = (0.4 * crop[edge_mask[y0:y1, x0:x1]] + 0.6 * np.array([0, 230, 255])).astype(np.uint8)
    k = 600 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    panels = []
    for uv, color, title, err in ((uv_before, (0, 0, 255), "ONCE", err_b), (uv_after, (0, 255, 0), "SONRA", err_a)):
        p = crop.copy()
        q = (uv[np.argsort(uv[:, 1])] - [x0, y0]) * k  # profil: satıra göre sıralı eğri
        cv2.polylines(p, [np.round(q).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        for x, y in np.round(q).astype(int):
            cv2.circle(p, (x, y), 2, color, -1, cv2.LINE_AA)
        label = title + (f"  kontur hata {err:.1f} px" if err is not None else "")
        cv2.putText(p, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(p, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        panels.append(p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.concatenate([panels[0], np.full((panels[0].shape[0], 8, 3), 255, np.uint8), panels[1]], 1))
