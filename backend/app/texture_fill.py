"""Görülmeyen doku bölgelerini doldurma (texture.bake_texture'dan SONRA ayrı adım).

Sahibi: A (texture.py B'nin; imzalarına dokunulmaz). main.py "texture" adımında bake_texture(return_mask=True)
sonrası çağrılır; NOSE3D_TEXTURE_FILL=0 → kapalı.

Sıra:
1. "Görüldü" maskesi = bake maskesi; yüz DIŞINDA (saç, kulak, boyun) ayrıca görülmedi sayılır:
   - baskın görünümde (en büyük n·v) izdüşen piksel kişi segmentasyonunun dışında (arka plan; p05'te kulak üstündeki
     kırmızı-beyaz sızıntı) ya da segmenter yoksa fotoğraf kenarının medyan rengine çok yakın,
   - en iyi n·v < GRAZE (sıyırarak görülen: yanlarda yatay çizgiler).
2. Ayna: görülmeyen texel'in 3B noktasının x-aynasına en yakın GÖRÜLEN texel (≤ MIRROR_TOL) rengi.
3. Bölge: kalan saç/kafa arkası/tepe → görülen saçın medyan rengi + hafif gürültü; boyun/çene altı → çene/boyundaki
   ten (yüz tenine yakın olanlar; kıyafet elenir); kulak → görülen kulak (aykırı renkler elenir) ya da yüz teni.
4. Görülen texel'lerden uzaklığa göre geniş geçiş (bake'in kendi doldurmasından → yeni dolguya), yalnızca dolgu
   texel'lerinde hafif bulanıklık. Görülen texel'ler BİREBİR korunur.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

ENABLED = os.environ.get("NOSE3D_TEXTURE_FILL", "1") not in ("0", "", "false")
GRAZE = 0.15  # yüz dışı texel'in en iyi n·v'si bunun altındaysa görülmedi sayılır
SEG_THR = 0.5  # kişi güveni
BG_DIST = 18.0  # segmenter yoksa: fotoğraf kenarı medyan rengine LAB uzaklığı bunun altı → arka plan
MIRROR_TOL = 0.004  # fit birimi (≈ m)
FEATHER = 24.0  # texel; görülenden bu uzaklıkta yeni dolgu tam ağırlık
BLUR = 2.0  # dolgu texel'lerinde
SKIN_DE = 22.0  # boyun/kulak örneği yüz teninden en fazla bu LAB uzaklığında
NOISE_AMP = (7.0, 5.0)  # (ince 3 mm, kaba 3 cm) 3B gürültü genliği, RGB seviyesi
REGION_SOFT = 12.0  # texel; bölge renkleri arası geçiş

_SEG: dict = {}


def _segmenter(asset_dir: Path | None):
    """MediaPipe selfie segmenter (bir kez); yoksa None."""
    if "seg" not in _SEG:
        _SEG["seg"] = None
        try:
            from mediapipe.tasks.python import BaseOptions, vision

            from app.flame_model import find_asset

            asset_dir = asset_dir or Path(__file__).resolve().parents[1] / "assets"
            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(find_asset(asset_dir, "selfie_segmenter.tflite"))),
                output_confidence_masks=True, output_category_mask=False)
            _SEG["seg"] = vision.ImageSegmenter.create_from_options(opts)
        except Exception as e:  # noqa: BLE001
            log.warning("texture_fill: segmenter yok (%s); arka plan kenar rengiyle tahmin edilir", e)
    return _SEG["seg"]


def person_mask(image: np.ndarray, asset_dir: Path | None = None) -> np.ndarray | None:
    seg = _segmenter(asset_dir)
    if seg is None:
        return None
    import mediapipe as mp

    res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image[..., :3])))
    return np.asarray(res.confidence_masks[-1].numpy_view(), dtype=np.float32).reshape(image.shape[:2])


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255.0), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def _robust_median(cols: np.ndarray, ref: np.ndarray | None = None, max_de: float | None = None) -> np.ndarray | None:
    """LAB'de aykırıları atan medyan renk (ref verilirse ona max_de'den uzak olanlar da atılır)."""
    if len(cols) < 20:
        return None
    lab = _lab(cols)
    keep = np.ones(len(cols), bool)
    if ref is not None and max_de is not None:
        keep &= np.linalg.norm(lab - _lab(ref[None])[0], axis=1) < max_de
    for _ in range(2):
        if keep.sum() < 20:
            return None
        med = np.median(lab[keep], 0)
        d = np.linalg.norm(lab - med, axis=1)
        keep &= d < max(12.0, 2.0 * np.median(d[keep]))
    return np.median(cols[keep], 0) if keep.sum() >= 20 else None


def _masked_blur(img: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Yalnızca m texel'lerinden beslenen normalize bulanıklık (UV adaları arasındaki boşluk karışmaz)."""
    m = m.astype(np.float32)
    src = img.astype(np.float32).reshape(img.shape[0], img.shape[1], -1)
    num = cv2.GaussianBlur(src * m[..., None], (0, 0), sigma).reshape(src.shape)  # cv2 tek kanalı düşürür
    den = cv2.GaussianBlur(m, (0, 0), sigma)[..., None]
    ok = den > 1e-3  # maskeden çok uzakta float gürültüsü patlamasın
    out = np.where(ok, num / np.maximum(den, 1e-3), src * m[..., None])
    return out.reshape(img.shape)


def _noise3d(points: np.ndarray, seed: int = 0) -> np.ndarray:
    """3B konumun fonksiyonu olan gürültü (rastgele Fourier bileşenleri): UV dikişlerinde süreklidir."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(points))
    for amp, wavelength in ((NOISE_AMP[0], 0.003), (NOISE_AMP[1], 0.03)):
        n = 24
        k = rng.standard_normal((n, 3))
        k *= (2 * np.pi / wavelength) / np.linalg.norm(k, axis=1, keepdims=True)
        phase = rng.uniform(0, 2 * np.pi, n)
        f = np.sin(points @ k.T + phase).sum(1) / np.sqrt(n / 2)
        out += amp * f
    return out


def texel_regions(faces: np.ndarray, fid: np.ndarray, points: np.ndarray, masks: dict, vertices: np.ndarray) -> np.ndarray:
    """Texel başına bölge: 0 yüz, 1 saç/kafa, 2 boyun, 3 kulak."""
    def inside(names):
        m = np.zeros(len(faces), bool)
        for n in names:
            if n in masks:
                m |= np.isin(faces, np.asarray(masks[n])).all(1)
        return m[fid]

    reg = np.ones(len(fid), np.int8)  # varsayılan saç/kafa (tepe, arka)
    ears = [masks[k] for k in ("left_ear", "right_ear") if k in masks]
    ear_bottom = min(float(vertices[np.asarray(e)][:, 1].min()) for e in ears) if ears else -0.06
    reg[points[:, 1] < ear_bottom] = 2  # kulak altı: boyun (ense dahil)
    reg[inside(["neck", "boundary"])] = 2
    reg[inside(["face", "forehead", "nose", "lips", "eye_region", "left_eyeball", "right_eyeball"])] = 0
    reg[inside(["left_ear", "right_ear"])] = 3
    return reg


def fill_unseen(tex: np.ndarray, seen_mask: np.ndarray, vertices: np.ndarray, faces: np.ndarray, raster,
                masks: dict, images: dict, cameras: dict, asset_dir: Path | None = None,
                report: dict | None = None) -> np.ndarray:
    """(S,S,3) uint8 doku → doldurulmuş doku. Yüz dışı arka plan/sıyırma texel'leri yeniden doldurulur;
    diğer görülen texel'ler birebir korunur."""
    from scipy.spatial import cKDTree

    from app.texture import camera_center, project_points, vertex_normals

    tex = np.asarray(tex, dtype=np.uint8)
    S = tex.shape[0]
    vertices = np.asarray(vertices, np.float64)
    faces = np.asarray(faces, np.int64)
    covered = raster.face_id >= 0
    cov_idx = np.flatnonzero(covered.ravel())
    fid = raster.face_id.ravel()[cov_idx]
    b = raster.bary.reshape(-1, 3)[cov_idx].astype(np.float64)
    points = np.einsum("nk,nkj->nj", b, vertices[faces[fid]])
    vn = vertex_normals(vertices, faces)
    normals = np.einsum("nk,nkj->nj", b, vn[faces[fid]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    reg = texel_regions(faces, fid, points, masks, vertices)
    flat = tex.reshape(-1, 3).astype(np.float64)
    col = flat[cov_idx]
    seen = np.asarray(seen_mask, bool).ravel()[cov_idx].copy()

    # 1) yüz dışı: baskın görünüm arka plan mı / sıyırma mı
    views = [v for v in images if images[v] is not None and cameras.get(v) is not None]
    best_ndv = np.full(len(points), -1.0)
    best_view = np.full(len(points), -1)
    xy_by = {}
    for i, v in enumerate(views):
        xy, depth = project_points(points, cameras[v])
        d = camera_center(cameras[v]) - points
        ndv = np.einsum("nj,nj->n", normals, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12))
        ndv[depth <= 0] = -1
        upd = ndv > best_ndv
        best_ndv[upd], best_view[upd] = ndv[upd], i
        xy_by[v] = xy
    off_face = reg != 0
    graze = off_face & seen & (best_ndv < GRAZE)
    bg = np.zeros(len(points), bool)
    for i, v in enumerate(views):
        sel = off_face & seen & (best_view == i)
        if not sel.any():
            continue
        img = images[v]
        H, W = img.shape[:2]
        xy = xy_by[v][sel]
        ix = np.clip(np.rint(xy[:, 0]).astype(int), 0, W - 1)
        iy = np.clip(np.rint(xy[:, 1]).astype(int), 0, H - 1)
        pm = person_mask(img, asset_dir)
        if pm is not None:
            bad = pm[iy, ix] < SEG_THR
        else:
            border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])[..., :3]
            bad = np.linalg.norm(_lab(img[iy, ix, :3]) - _lab(np.median(border, 0)[None])[0], axis=1) < BG_DIST
        idx = np.flatnonzero(sel)
        bg[idx[bad]] = True
    seen &= ~(graze | bg)

    # Yüzün görülmeyen texel'leri (burun delikleri, göz) bake'in kendi özel doldurmasıyla kalır: dokunulmaz.
    unseen = ~seen & (reg != 0)
    face_skin = _robust_median(col[seen & (reg == 0) & (np.abs(points[:, 0]) > 0.025)]) \
        if (seen & (reg == 0)).sum() >= 20 else None
    face_skin = np.asarray(face_skin if face_skin is not None else [190.0, 150.0, 130.0])
    # çene altı: önden bakışta oraya kıyafet/arka plan yansır → ten olmayan boyun texel'i görülmemiş sayılır
    chin_y = float(points[reg == 0, 1].min()) if (reg == 0).any() else -0.08
    under_chin = (reg == 2) & (points[:, 1] > chin_y - 0.035) & (points[:, 2] > 0)
    not_skin = np.linalg.norm(_lab(col) - _lab(face_skin[None])[0], axis=1) > SKIN_DE * 1.5
    seen &= ~(under_chin & not_skin)
    unseen = ~seen & (reg != 0)

    # 2) ayna: yalnızca boyun ve yalnızca ten benzeri kaynak (saç asimetrik → yama; kıyafet/arka plan/saç taşınmaz;
    #    kulakta küpe → bölge rengi)
    filled = np.zeros(len(points), bool)
    mirror_col = np.zeros((len(points), 3))
    skin_like = seen & (np.linalg.norm(_lab(col) - _lab(face_skin[None])[0], axis=1) < SKIN_DE * 1.2)
    mir_ok = unseen & (reg == 2)
    if skin_like.any() and mir_ok.any():
        tree = cKDTree(points[skin_like])
        dist, j = tree.query(points[mir_ok] * np.array([-1.0, 1.0, 1.0]), distance_upper_bound=MIRROR_TOL)
        ok = np.isfinite(dist)
        u = np.flatnonzero(mir_ok)
        mirror_col[u[ok]] = col[skin_like][j[ok]]
        filled[u[ok]] = True

    # 3) bölge renkleri
    hair = _robust_median(col[seen & (reg == 1)])
    jaw =seen & (((reg == 0) & (points[:, 1] < chin_y + 0.025)) | (reg == 2))
    neck = _robust_median(col[jaw], face_skin, SKIN_DE)
    ear = _robust_median(col[seen & (reg == 3)], face_skin, SKIN_DE * 1.5)
    region_rgb = {1: hair if hair is not None else face_skin * 0.45, 2: neck if neck is not None else face_skin * 0.93,
                  3: ear if ear is not None else face_skin, 0: face_skin}
    um = np.zeros(S * S, bool)
    um[cov_idx[unseen]] = True
    um = um.reshape(S, S)

    def to_img(vals):
        img = np.zeros((S * S, vals.shape[1]))
        img[cov_idx] = vals
        return img.reshape(S, S, -1)

    # bölge rengi ve gürültü genliği alanı: bölge sınırlarında yumuşak geçiş (sert çizgi yok)
    reg_col = np.stack([np.asarray(region_rgb[int(r)], float) for r in reg])
    amp = np.where(reg == 1, 1.0, 0.35)[:, None]
    soft = _masked_blur(to_img(np.hstack([reg_col, amp])), um, REGION_SOFT).reshape(-1, 4)[cov_idx]
    fill_col = soft[:, :3] + soft[:, 3:4] * _noise3d(points)[:, None]
    # ayna rengi, yumuşak maskeyle bölge rengine karışır
    mw = _masked_blur(to_img(filled[:, None].astype(float)), um, 4.0).reshape(-1)[cov_idx] * filled
    mc = _masked_blur(to_img(mirror_col), um & to_img(filled[:, None].astype(float))[..., 0].astype(bool), 2.0).reshape(-1, 3)[cov_idx]
    fill_col = mw[:, None] * mc + (1 - mw[:, None]) * fill_col

    # 4) geçiş: görülen renklerin yumuşak uzantısından (E) yeni dolguya (F); dolguda hafif bulanıklık
    F = _masked_blur(to_img(fill_col), um, BLUR)
    sm = np.zeros((S, S), np.uint8)
    sm.ravel()[cov_idx[seen]] = 1
    E = _masked_blur(tex.astype(np.float64), sm.astype(bool), FEATHER / 2)
    dist = cv2.distanceTransform((1 - sm).astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(dist / FEATHER, 0.0, 1.0)
    out = E * (1 - alpha[..., None]) + F * alpha[..., None]
    res = np.where(um[..., None], out, tex.astype(np.float64))
    res = np.clip(np.rint(res), 0, 255).astype(np.uint8)
    keep = np.zeros(S * S, bool)
    keep[cov_idx[seen]] = True
    res.reshape(-1, 3)[keep] = tex.reshape(-1, 3)[keep]  # görülenler birebir
    if report is not None:
        report.update(unseen=int(unseen.sum()), mirrored=int(filled.sum()), graze=int(graze.sum()), background=int(bg.sum()),
                      hair_rgb=None if hair is None else np.round(hair).tolist(),
                      neck_rgb=None if neck is None else np.round(neck).tolist(),
                      ear_rgb=None if ear is None else np.round(ear).tolist(), segmenter=_SEG.get("seg") is not None)
    return res
