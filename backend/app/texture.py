"""UV doku pişirme: fotoğraflar → FLAME UV haritası (saf NumPy, nvdiffrast yok).

Sahibi: B

Her texel → 3D nokta → her kameraya izdüşüm → bilineer renk örnekleme (v2, çok görünüm):
- görünürlük: n·v > 0 ve düşük çözünürlüklü NumPy z-buffer (texel noktaları derinlik haritasına yazılır)
- ağırlık = max(0, n·v)^k × görünürlük × görüntü kenarında yumuşak azalma
- dikiş yumuşatma: görünüm ağırlık haritaları UV'de bulanıklaştırılır (feathering)
- renk eşleme: ±45 görünümleri ön görünüme LAB ortalama/std ile uydurulur (örtüşen bölgede)
- göz küreleri ve burun delikleri YALNIZCA ön fotoğraftan (±45 eğik bakışta yanlış renk taşır)
- v3 (görünmeyen bölgeler):
  - silüet payı: mesh silüetine `silhouette_margin` kadar yakın örnekler zayıflar (kenarda arka plan karışır)
  - güven: toplam ağırlık `min_confidence` altındaysa fotoğraf rengi doldurma rengine yumuşakça geçer
    (yatık açıdan görülen birkaç piksel geniş alana yayılıp çizgi çizgi leke yapmasın)
  - bölge referansı: cilt rengi = yanak medyanı (ön foto); saç rengi = görülen kafa üstü (scalp) texel'lerinden
  - red: boyun/kulak/sınırda cilde, kafa üstünde cilde ve saça uzak renkler (tişört, yaka, duvar) atılır
  - mesh üzerinde doldurma: görülmeyen vertex renkleri komşuluk üzerinden yayılır, uzakta bölge rengine
    (kafa üstü → saç, diğer → cilt) iner; UV dikişinde sıçrama olmaz
- UV boşlukları (hiçbir üçgenin olmadığı texel'ler): bulanık uzatma (mip/bilineer sızıntı olmasın)

Kurallar:
- Doku görüntüsünde satır 0 = v=1 (OBJ/trimesh kuralı; GLB'ye yazarken trimesh çevirir).
- Kamera kuralı = fit.Camera (A), OpenCV: X_cv = R·X_head + t (x sağ, y aşağı, z ileri),
  u = W/2 + f·x/z, v = H/2 + f·y/z; z > 0 kameranın önü. X_head: fit çerçevesi (ölçeksiz).
- Üçgenler dışa bakan CCW sarımda olmalı (glTF ile aynı).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

DEFAULT_SKIN_RGB = np.array([190.0, 150.0, 130.0])
NOSTRIL_NY = -0.3  # burun maskesinde bu değerden aşağı bakan normal → burun deliği bölgesi (yalnızca ön foto)
NOSTRIL_RGB = np.array([55, 38, 34], dtype=np.uint8)  # ön fotoğrafın görmediği burun deliği texel'leri (sabit koyu)
# v3: kullanılan FLAME_masks bölgeleri (vertex indeksleri)
REGION_KEYS = ("face", "forehead", "eye_region", "lips", "nose", "scalp", "neck", "left_ear", "right_ear", "boundary")
STRICT_REGIONS = ("neck", "left_ear", "right_ear", "boundary")  # burada yalnızca cilde yakın renk kabul edilir
L_WEIGHT = 0.5  # renk uzaklığında aydınlık farkının ağırlığı (gölgedeki cilt reddedilmesin, kroma belirleyici)


@dataclass
class UVRaster:
    """UV uzayında texel → (yüz, barisentrik) eşlemesi. UV düzeni sabit olduğu için bir kez hesaplanır."""

    size: int
    face_id: np.ndarray  # (S, S) int32, -1 = boş texel
    bary: np.ndarray  # (S, S, 3) float32


def rasterize_uv(uv: np.ndarray, uv_faces: np.ndarray, size: int = 1024) -> UVRaster:
    """UV üçgenlerini texel ızgarasına rasterleştirir (uygulama açılışında bir kez)."""
    uv = np.asarray(uv, dtype=np.float64)
    px = np.empty_like(uv)
    px[:, 0] = uv[:, 0] * size - 0.5
    px[:, 1] = (1.0 - uv[:, 1]) * size - 0.5  # v-flip: satır 0 = v=1

    face_id = np.full((size, size), -1, dtype=np.int32)
    bary = np.zeros((size, size, 3), dtype=np.float32)
    eps = -1e-6
    for f, (a, b, c) in enumerate(np.asarray(uv_faces)):
        p0, p1, p2 = px[a], px[b], px[c]
        x0 = max(int(np.floor(min(p0[0], p1[0], p2[0]))), 0)
        x1 = min(int(np.ceil(max(p0[0], p1[0], p2[0]))), size - 1)
        y0 = max(int(np.floor(min(p0[1], p1[1], p2[1]))), 0)
        y1 = min(int(np.ceil(max(p0[1], p1[1], p2[1]))), size - 1)
        if x0 > x1 or y0 > y1:
            continue
        det = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(det) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        w0 = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) / det
        w1 = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not inside.any():
            continue
        yy, xx = ys[inside], xs[inside]
        face_id[yy, xx] = f
        bary[yy, xx] = np.stack([w0[inside], w1[inside], w2[inside]], axis=1)
    return UVRaster(size=size, face_id=face_id, bary=bary)


def project_points(points: np.ndarray, cam) -> tuple[np.ndarray, np.ndarray]:
    """(N,3) kafa çerçevesi noktalarını piksele izdüşürür (fit.Camera.project ile aynı, OpenCV kuralı).

    Returns: ((N,2) piksel xy, (N,) derinlik; > 0 = kamera önünde).
    """
    R = np.asarray(cam.R, dtype=np.float64)
    t = np.asarray(cam.t, dtype=np.float64).reshape(3)
    H, W = cam.image_size
    Xc = points @ R.T + t
    depth = Xc[:, 2]
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    u = W / 2.0 + cam.focal * Xc[:, 0] / safe
    v = H / 2.0 + cam.focal * Xc[:, 1] / safe
    return np.stack([u, v], axis=1), depth


def camera_center(cam) -> np.ndarray:
    R = np.asarray(cam.R, dtype=np.float64)
    return -R.T @ np.asarray(cam.t, dtype=np.float64).reshape(3)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    tri = v[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # alanla ağırlıklı
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def sample_bilinear(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """HxWxC görüntüden (N,2) piksel koordinatlarında bilineer örnek (piksel merkezi = tam sayı)."""
    H, W = image.shape[:2]
    x = np.clip(xy[:, 0], 0, W - 1)
    y = np.clip(xy[:, 1], 0, H - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    img = image.astype(np.float64)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def bake_texture(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    uv_faces: np.ndarray,
    images: dict[str, np.ndarray],
    cameras: dict,
    size: int = 1024,
    raster: UVRaster | None = None,
    k: float = 2.0,
    return_mask: bool = False,
    *,
    zbuffer_res: int = 256,
    zbuffer_tol: float = 0.006,
    edge_frac: float = 0.03,
    feather_sigma: float = 3.0,
    color_match: bool = True,
    reference_view: str = "front",
    eyes: list[np.ndarray] | None = None,
    nose: np.ndarray | None = None,
    timings: dict | None = None,
    view_weights: dict[str, float] | None = None,
    regions: dict[str, np.ndarray] | None = None,
    silhouette_margin: float = 0.02,
    min_confidence: float = 0.1,
    reject_de: float = 25.0,
    hair_dl: float = 20.0,
    fill: str = "mesh",
    fill_prior: float = 0.2,
    debug: dict | None = None,
):
    """Fotoğraflardan (size, size, 3) uint8 RGB doku üretir (v2: çok görünüm).

    Args:
        vertices: (V, 3) fit çerçevesi (FLAME sırası).
        faces: (F, 3) vertex indeksleri.
        uv: (U, 2) UV koordinatları.
        uv_faces: (F, 3) UV indeksleri (faces ile aynı sırada).
        images: görünüm → HxWx3 RGB uint8 (ör. front, right45, left45).
        cameras: görünüm → R, t, focal, image_size alanları olan nesne (fit.Camera).
        size: doku çözünürlüğü; `raster` verilirse onun boyutu kullanılır.
        raster: önceden hesaplanmış `rasterize_uv` sonucu (hız için).
        k: n·v üssü; büyüdükçe dik bakan görünüm baskınlaşır.
        return_mask: True ise (doku, fotoğraftan renk alan texel maskesi) döndürür.
        zbuffer_res: görünürlük için derinlik haritasının uzun kenarı (piksel).
        zbuffer_tol: derinlik toleransı (fit çerçevesi birimi, ≈ metre).
        edge_frac: görüntü kenarına bu oran kadar yaklaşınca ağırlık yumuşakça 0'a iner.
        feather_sigma: dikiş yumuşatma; görünüm ağırlık haritaları UV'de bu sigma (texel) ile bulanıklaşır.
        color_match: ±45 vb. görünümleri `reference_view`'a LAB ortalama/std eşlemesiyle uydurur.
        eyes: göz küresi vertex indeks dizileri (ör. [masks["left_eyeball"], masks["right_eyeball"]]);
            verilirse göz küreleri yalnızca `reference_view` (ön) fotoğrafından renk alır.
        nose: burun maskesi vertex indeksleri; maskenin aşağı bakan yüzeyi (n_y < NOSTRIL_NY: burun
            delikleri, kolumella altı, kanat tabanı) yalnızca ön fotoğraftan renk alır; ön fotoğrafın
            görmediği kısmı sabit koyu renk (NOSTRIL_RGB) olur, komşu renkler içeri sızmaz.
        timings: verilirse adım adım ms yazılır.
        view_weights: görünüm → ağırlık çarpanı (varsayılan 1; ör. video kareleri 0.5). Göz/burun deliği
            texel'leri zaten yalnızca `reference_view`'dan renk alır.
        regions: FLAME_masks sözlüğü (bölge → vertex indeksleri); REGION_KEYS dışındakiler yok sayılır.
            Yoksa bölge reddi ve saç tespiti yapılmaz, her yer cilt referansına doldurulur.
        silhouette_margin: mesh silüetine bu oran (görüntü uzun kenarı) kadar yakın örneklerin ağırlığı
            silüete doğru 0'a iner. 0 → kapalı.
        min_confidence: toplam ağırlık bunun altındaysa fotoğraf rengi doldurma rengiyle karışır
            (ndv^2 ≈ 0.1 → ~72° yatık bakış). 0 → kapalı (v2: görülen her texel %100 fotoğraf).
        reject_de: bölge reddi eşiği (LAB, aydınlık farkı L_WEIGHT ile).
        hair_dl: kafa üstünde cilt aydınlığından bu kadar koyu texel'ler saç sayılır.
        fill: "mesh" (v3, vertex komşuluğunda yayma) veya "blur" (v2, UV'de bulanık uzatma + ortalama renk).
        fill_prior: mesh doldurmada bölge rengine çekme gücü; küçüldükçe görülen renk daha uzağa yayılır.
        debug: verilirse "confidence" (S,S float32), "skin_rgb", "hair_rgb", "rejected" yazılır.
    """
    clock = _Clock(timings)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if raster is None:
        raster = rasterize_uv(uv, uv_faces, size)
    S = raster.size

    covered = raster.face_id >= 0
    cov_idx = np.flatnonzero(covered.ravel())
    fid = raster.face_id.ravel()[cov_idx]
    b = raster.bary.reshape(-1, 3)[cov_idx].astype(np.float64)
    tri_faces = faces[fid]
    points = np.einsum("nk,nkj->nj", b, vertices[tri_faces])
    vn = vertex_normals(vertices, faces)
    normals = np.einsum("nk,nkj->nj", b, vn[tri_faces])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    front_only = np.zeros(len(points), dtype=bool)  # yalnızca ön fotoğraftan renk alacak texel'ler
    for idx in eyes or []:
        front_only |= np.isin(faces, np.asarray(idx)).all(1)[fid]
    nostril = np.zeros(len(points), dtype=bool)
    if nose is not None:
        nostril = np.isin(faces, np.asarray(nose)).all(1)[fid] & (normals[:, 1] < NOSTRIL_NY)
        front_only |= nostril
    clock("points")

    order = sorted((v for v in images if images[v] is not None and cameras.get(v) is not None), key=lambda v: v != reference_view)
    weights: dict[str, np.ndarray] = {}
    colors: dict[str, np.ndarray] = {}
    for view in order:
        img, cam = images[view], cameras[view]
        H, W = img.shape[:2]
        xy, depth = project_points(points, cam)
        dirs = camera_center(cam) - points
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        ndv = np.einsum("nj,nj->n", normals, dirs)
        inside = (depth > 0) & (xy[:, 0] >= 0) & (xy[:, 0] <= W - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= H - 1)
        valid = inside & (ndv > 0)
        valid[valid] = _zbuffer_visible(
            xy[inside], depth[inside], depth[valid], xy[valid], ndv[valid], cam.focal, H, W, zbuffer_res, zbuffer_tol
        )
        w = np.zeros(len(points))
        if valid.any():
            edge = np.minimum.reduce([xy[valid, 0], W - 1 - xy[valid, 0], xy[valid, 1], H - 1 - xy[valid, 1]])
            w[valid] = np.clip(ndv[valid], 0, 1) ** k * np.clip(edge / max(edge_frac * max(H, W), 1e-6), 0, 1)
            if silhouette_margin > 0:
                w[valid] *= _silhouette_falloff(xy[inside], xy[valid], H, W, silhouette_margin)
            if view != reference_view:
                w[front_only] = 0.0
            w *= (view_weights or {}).get(view, 1.0)
            col = np.zeros((len(points), 3), dtype=np.float32)
            col[valid] = sample_bilinear(img[..., :3], xy[valid])
            weights[view], colors[view] = w, col
        clock(f"view:{view}")

    if feather_sigma > 0:
        for view, w in weights.items():
            img_w = np.zeros(S * S, dtype=np.float32)
            img_w[cov_idx] = w
            blurred = cv2.GaussianBlur(img_w.reshape(S, S), (0, 0), feather_sigma).ravel()[cov_idx]
            weights[view] = np.where(w > 0, blurred, 0.0)
        clock("feather")

    if color_match and reference_view in weights:
        for view in weights:
            if view != reference_view:
                colors[view] = _match_lab(colors[view], weights[view], colors[reference_view], weights[reference_view])
        clock("color_match")

    # v3: bölge maskeleri (texel başına), cilt/saç referansı, uzak renklerin reddi
    reg_v = {key: np.asarray(regions[key]) for key in REGION_KEYS if regions and key in regions}
    reg_t = {key: np.isin(faces, idx).all(1)[fid] for key, idx in reg_v.items()}
    skin_lab = _skin_reference(colors, weights, reference_view, reg_t)
    hair_lab = _hair_reference(colors, weights, reg_t["scalp"], skin_lab, hair_dl) if "scalp" in reg_t else None
    rejected = 0
    if reg_t:
        strict = np.zeros(len(points), dtype=bool)
        for key in STRICT_REGIONS:
            if key in reg_t:
                strict |= reg_t[key]
        scalp = reg_t.get("scalp", np.zeros(len(points), dtype=bool))
        for view, w in weights.items():
            sel = (w > 0) & (strict | scalp)
            if not sel.any():
                continue
            lab = _rgb_to_lab(colors[view][sel])
            ok = _lab_dist(lab, skin_lab) <= reject_de
            if hair_lab is not None:
                ok |= scalp[sel] & (_lab_dist(lab, hair_lab) <= reject_de)
            bad = np.flatnonzero(sel)[~ok]
            rejected += len(bad)
            weights[view] = w.copy()
            weights[view][bad] = 0.0
    clock("regions")

    acc = np.zeros((len(points), 3))
    wsum = np.zeros(len(points))
    for view, w in weights.items():
        acc += w[:, None] * colors[view]
        wsum += w
    seen = wsum > 1e-8
    photo = np.zeros((len(points), 3))
    photo[seen] = acc[seen] / wsum[seen, None]
    if min_confidence > 0:
        conf = np.clip(wsum / min_confidence, 0.0, 1.0)
        conf[front_only] = seen[front_only]  # göz/burun deliği: v2 davranışı (ön foto ya da sabit renk)
    else:
        conf = seen.astype(np.float64)

    tex = np.zeros((S, S, 3))
    mask = np.zeros((S, S), dtype=bool)
    mask.ravel()[cov_idx[seen]] = True
    skin_rgb = _lab_to_rgb(skin_lab[None])[0]
    hair_rgb = _lab_to_rgb(hair_lab[None])[0] if hair_lab is not None else None
    if fill == "mesh":
        target = np.broadcast_to(skin_rgb, (len(vertices), 3)).copy()
        if hair_rgb is not None:
            target[reg_v["scalp"]] = hair_rgb
        vfill = _mesh_fill(len(vertices), faces, tri_faces, b, photo, conf, target, fill_prior)
        filled = np.einsum("nk,nkj->nj", b, vfill[tri_faces])
        tex.reshape(-1, 3)[cov_idx] = conf[:, None] * photo + (1 - conf[:, None]) * filled
        tex.reshape(-1, 3)[cov_idx[nostril & ~seen]] = NOSTRIL_RGB
        out = fill_holes(tex, covered)  # yalnızca UV boşlukları (üçgen dışı texel'ler)
    else:
        tex.reshape(-1, 3)[cov_idx[seen]] = photo[seen]
        out = fill_holes(tex, mask)
        out.reshape(-1, 3)[cov_idx[nostril & ~seen]] = NOSTRIL_RGB
    clock("blend_fill")

    if debug is not None:
        conf_img = np.zeros((S, S), dtype=np.float32)
        conf_img.ravel()[cov_idx] = conf
        debug.update(confidence=conf_img, skin_rgb=skin_rgb, hair_rgb=hair_rgb, rejected=rejected)
    return (out, mask) if return_mask else out


class _Clock:
    def __init__(self, sink: dict | None) -> None:
        self.sink, self.t = sink, time.perf_counter()

    def __call__(self, name: str) -> None:
        if self.sink is not None:
            now = time.perf_counter()
            self.sink[name] = round((now - self.t) * 1000)
            self.t = now


def _zbuffer_visible(xy_all, depth_all, depth_q, xy_q, ndv_q, focal, H, W, res, tol) -> np.ndarray:
    """Düşük çözünürlüklü NumPy z-buffer: tüm yüzey örnekleri (texel noktaları) pikseline en küçük
    derinliği yazar; sorgu noktası o pikseldeki en öndeki yüzeyden toleranstan fazla gerideyse görünmez.

    Tolerans = tol + piksel ayak izi × tan(θ): eğik yüzey kaba pikselde kendi kendini örtmesin.
    """
    s = res / max(H, W)
    zh, zw = max(1, int(np.ceil(H * s))), max(1, int(np.ceil(W * s)))

    def cell(xy):
        ix = np.clip((xy[:, 0] * s).astype(np.int64), 0, zw - 1)
        iy = np.clip((xy[:, 1] * s).astype(np.int64), 0, zh - 1)
        return iy * zw + ix

    zbuf = np.full(zh * zw, np.inf)
    np.minimum.at(zbuf, cell(xy_all), depth_all)
    footprint = depth_q / (focal * s)  # z-buffer pikselinin dünyadaki genişliği
    c = np.clip(ndv_q, 0.05, 1.0)
    slack = tol + np.minimum(footprint * np.sqrt(1 - c * c) / c, 0.02)
    return depth_q <= zbuf[cell(xy_q)] + slack


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((rgb / 255.0).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return np.clip(rgb * 255.0, 0, 255)


def _match_lab(col, w, ref_col, ref_w, thr: float = 0.05, min_overlap: int = 200) -> np.ndarray:
    """Görünüm rengini, referansla örtüşen bölgede LAB ortalama/std eşlemesiyle referansa uydurur."""
    overlap = (w > thr) & (ref_w > thr)
    if overlap.sum() < min_overlap:
        return col
    lab_v, lab_r = _rgb_to_lab(col[overlap]), _rgb_to_lab(ref_col[overlap])
    mu_v, mu_r = lab_v.mean(0), lab_r.mean(0)
    ratio = np.clip(lab_r.std(0) / np.maximum(lab_v.std(0), 1e-3), 0.5, 2.0)
    sel = w > 0
    out = col.copy()
    out[sel] = _lab_to_rgb((_rgb_to_lab(col[sel]) - mu_v) * ratio + mu_r)
    return out


def _silhouette_falloff(xy_all, xy_q, H, W, margin_frac: float, res: int = 512) -> np.ndarray:
    """Mesh'in görüntüdeki silüetine uzaklığa göre 0..1 çarpan: silüette 0, `margin_frac` içeride 1.

    Silüet, tüm yüzey örneklerinin (texel noktaları) düşük çözünürlüklü doluluk haritasıdır. Fit silüeti
    gerçek kafadan birkaç piksel büyük olduğunda kenar texel'leri arka planı (duvar) örnekler.
    Görüntü kenarı silüet sayılmaz (onu edge_frac halleder).
    """
    s = res / max(H, W)
    zh, zw = max(1, int(np.ceil(H * s))), max(1, int(np.ceil(W * s)))
    ix_all = np.clip((xy_all[:, 0] * s).astype(np.int64), 0, zw - 1)
    iy_all = np.clip((xy_all[:, 1] * s).astype(np.int64), 0, zh - 1)
    occ = np.zeros((zh, zw), dtype=np.uint8)
    occ[iy_all, ix_all] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # seyrek örnek delikleri
    occ = cv2.copyMakeBorder(occ, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    dist = cv2.distanceTransform(occ, cv2.DIST_L2, 3)[1:-1, 1:-1]
    ix = np.clip((xy_q[:, 0] * s).astype(np.int64), 0, zw - 1)
    iy = np.clip((xy_q[:, 1] * s).astype(np.int64), 0, zh - 1)
    return np.clip((dist[iy, ix] - 1.0) / max(margin_frac * res, 1.0), 0.0, 1.0)


def _lab_dist(lab: np.ndarray, ref_lab: np.ndarray) -> np.ndarray:
    """LAB uzaklığı; aydınlık farkı L_WEIGHT ile küçültülür (gölge cilt rengi sayılır, tişört/duvar değil)."""
    d = lab - ref_lab
    return np.sqrt((L_WEIGHT * d[:, 0]) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)


def _skin_reference(colors, weights, reference_view, reg_t, min_w: float = 0.25) -> np.ndarray:
    """Cilt rengi (LAB): ön fotoğrafta dik görülen yanak texel'lerinin medyanı.

    Yanak = face − (göz, dudak, burun, alın). Tüm görülenlerin ortalaması saç/kaş/tişörtü de katar ve
    rengi karartır. Bölge yoksa ya da yanak az görülürse dik görülen tüm texel'ler kullanılır.
    """
    if not weights:
        return _rgb_to_lab(DEFAULT_SKIN_RGB[None])[0]
    view = reference_view if reference_view in weights else max(weights, key=lambda v: weights[v].sum())
    w = weights[view]
    good = w >= min_w
    if "face" in reg_t:
        cheek = reg_t["face"].copy()
        for key in ("eye_region", "lips", "nose", "forehead"):
            if key in reg_t:
                cheek &= ~reg_t[key]
        if (good & cheek).sum() >= 200:
            good &= cheek
    if good.sum() < 50:
        good = w > 0
    if not good.any():
        return _rgb_to_lab(DEFAULT_SKIN_RGB[None])[0]
    return np.median(_rgb_to_lab(colors[view][good]), axis=0)


def _hair_reference(colors, weights, scalp, skin_lab, hair_dl, min_w: float = 0.05,
                    min_frac: float = 0.3, min_count: int = 100) -> np.ndarray | None:
    """Saç rengi (LAB): görülen kafa üstü texel'lerinden ciltten `hair_dl` koyu olanların medyanı.

    Görülen kafa üstünün en az `min_frac`'ı koyu değilse (kel / açık renk saç) None → cilt ile doldurulur.
    """
    labs = [_rgb_to_lab(colors[v][scalp & (w >= min_w)]) for v, w in weights.items() if (scalp & (w >= min_w)).any()]
    if not labs:
        return None
    lab = np.concatenate(labs)
    hairy = lab[:, 0] < skin_lab[0] - hair_dl
    if hairy.sum() < min_count or hairy.mean() < min_frac:
        return None
    return np.median(lab[hairy], axis=0)


def _mesh_fill(n_vertices, faces, tri_faces, bary, photo, conf, target, prior, data_weight: float = 10.0):
    """Vertex renkleri: görülen yerde fotoğrafa, uzakta bölge rengine (`target`) yakın, komşular arası pürüzsüz.

    min Σ_kenar |c_i − c_j|² + Σ_i data_weight·g_i·|c_i − o_i|² + prior·|c_i − target_i|²
    (g_i: vertex'in texel'lerindeki ortalama güven, o_i: güven ağırlıklı fotoğraf rengi).
    Tek seyrek doğrusal sistem; FLAME (5023 vertex) için birkaç on ms. Mesh üzerinde çalıştığı için
    UV dikişinde sıçrama yok.
    """
    wb = bary * conf[:, None]
    g_num = np.zeros(n_vertices)
    g_den = np.zeros(n_vertices)
    o_num = np.zeros((n_vertices, 3))
    for k in range(3):
        np.add.at(g_num, tri_faces[:, k], wb[:, k])
        np.add.at(g_den, tri_faces[:, k], bary[:, k])
        np.add.at(o_num, tri_faces[:, k], wb[:, k, None] * photo)
    g = g_num / np.maximum(g_den, 1e-12)
    obs = o_num / np.maximum(g_num, 1e-12)[:, None]

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_vertices, n_vertices))
    adj = (adj + adj.T).tocsr()
    lap = sp.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj
    d = data_weight * g + prior
    A = (lap + sp.diags(d)).tocsc()
    rhs = (data_weight * g)[:, None] * obs + prior * target
    return np.asarray(spsolve(A, rhs)).reshape(n_vertices, 3)


def fill_holes(texture: np.ndarray, valid_mask: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    """Hiçbir görünümün görmediği texel'leri doldurur: kenarda bulanık uzatma, uzakta ortalama ten rengi.

    Gerçek renkli texel'ler değişmez. UV boşlukları da doldurulur (mip/bilineer dikiş sızıntısını önler).
    """
    tex = np.asarray(texture, dtype=np.float32)
    m = valid_mask.astype(np.float32)
    mean = tex[valid_mask].mean(axis=0) if valid_mask.any() else DEFAULT_SKIN_RGB
    num = cv2.GaussianBlur(tex * m[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    ext = num / np.maximum(den, 1e-6)[..., None]
    alpha = np.clip(den / 0.2, 0, 1)[..., None]
    filled = alpha * ext + (1 - alpha) * mean.astype(np.float32)
    out = np.where(valid_mask[..., None], tex, filled)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def save_projection_overlay(image: np.ndarray, vertices: np.ndarray, faces: np.ndarray, cam, out_path,
                            axis_len: float = 0.05) -> None:
    """Mesh'i (bake_texture ile AYNI izdüşümle) fotoğrafın üstüne çizer: kameraya bakan yüzlerin tel
    kafesi + orijinde eksen oku (X kırmızı = kişinin solu, Y yeşil = yukarı, Z mavi = öne).
    Eksen dönmesi / aynalama / ölçek hatalarının görsel kanıtı (debug/<view>_mesh.png)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    xy, depth = project_points(vertices, cam)
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    facing = np.einsum("fj,fj->f", fn, camera_center(cam) - tri.mean(1)) > 0
    keep = facing & (depth[faces] > 0).all(1)
    canvas = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2BGR)
    wire = canvas.copy()
    polys = [np.rint(xy[f]).astype(np.int32).reshape(-1, 1, 2) for f in faces[keep]]
    cv2.polylines(wire, polys, isClosed=True, color=(80, 255, 80), thickness=1, lineType=cv2.LINE_AA)
    canvas = cv2.addWeighted(wire, 0.45, canvas, 0.55, 0)
    o, _ = project_points(np.zeros((1, 3)), cam)
    for axis, color in ((0, (0, 0, 255)), (1, (0, 200, 0)), (2, (255, 80, 0))):  # BGR
        end = np.zeros((1, 3))
        end[0, axis] = axis_len
        e, _ = project_points(end, cam)
        cv2.arrowedLine(canvas, tuple(np.rint(o[0]).astype(int)), tuple(np.rint(e[0]).astype(int)), color, 2,
                        cv2.LINE_AA, tipLength=0.2)
    cv2.imwrite(str(out_path), canvas)
