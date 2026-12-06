"""UV doku pişirme: fotoğraflar → FLAME UV haritası (saf NumPy, nvdiffrast yok).

Sahibi: B

Her texel → 3D nokta → her kameraya izdüşüm → bilineer renk örnekleme (v2, çok görünüm):
- görünürlük: n·v > 0 ve düşük çözünürlüklü NumPy z-buffer (texel noktaları derinlik haritasına yazılır)
- ağırlık = max(0, n·v)^k × görünürlük × görüntü kenarında yumuşak azalma
- dikiş yumuşatma: görünüm ağırlık haritaları UV'de bulanıklaştırılır (feathering)
- renk eşleme: ±45 görünümleri ön görünüme LAB ortalama/std ile uydurulur (örtüşen bölgede)
- delik doldurma: bulanık uzatma + ortalama ten rengi
- göz küreleri ve burun delikleri YALNIZCA ön fotoğraftan (±45 eğik bakışta yanlış renk taşır)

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

DEFAULT_SKIN_RGB = np.array([190.0, 150.0, 130.0])
NOSTRIL_NY = -0.3  # burun maskesinde bu değerden aşağı bakan normal → burun deliği bölgesi (yalnızca ön foto)
CAVITY_DEPTH_M = 0.003  # burun deliği çukuru: yumuşatılmış yüzeyin en az bu kadar (3 mm) içinde
CAVITY_MAX_X_M = 0.012  # ... ve orta hattan en çok 12 mm uzakta (kanat-yanak oluğunu dışarıda bırakır)
NOSTRIL_RGB = np.array([55, 38, 34], dtype=np.uint8)  # yedek: burun deliği texel'inin yakınında ön fotoğrafın gördüğü komşu yoksa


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


def nostril_cavity_vertices(vertices: np.ndarray, faces: np.ndarray, nose) -> np.ndarray:
    """Burun maskesinde, gerçek burun deliği çukurunu (açıklığın iç yüzeyi) oluşturan vertex'ler (bool, N).

    Yüzey 30 adım komşu-ortalamasıyla yumuşatılır; vertex yumuşak yüzeyin normal yönünde en az CAVITY_DEPTH_M
    İÇİNDE ve orta hatta CAVITY_MAX_X_M'den yakınsa çukurdur. Yalnızca geometriye bakar (FLAME topolojisi sabit,
    ama fit'in gerçek şekli kullanılır): fotoğraftaki koyuluk bu bölgeye düşüyorsa gerçek deliktir.
    """
    import scipy.sparse as sp

    n = len(vertices)
    r = np.concatenate([faces[:, a] for a in (0, 1, 2, 1, 2, 0)])
    c = np.concatenate([faces[:, a] for a in (1, 2, 0, 0, 1, 2)])
    W = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    W.data[:] = 1.0
    W = sp.diags(1.0 / np.maximum(np.asarray(W.sum(1)).ravel(), 1.0)) @ W
    smooth = vertices
    for _ in range(30):
        smooth = W @ smooth
    depth = np.einsum("nj,nj->n", vertices - smooth, vertex_normals(vertices, faces))  # < 0: çukur
    cav = np.zeros(n, dtype=bool)
    nose = np.asarray(nose)
    cav[nose] = (depth[nose] < -CAVITY_DEPTH_M) & (np.abs(vertices[nose, 0]) < CAVITY_MAX_X_M)
    return cav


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
    nostril_cavity: bool = True,
    eyes: list[np.ndarray] | None = None,
    nose: np.ndarray | None = None,
    timings: dict | None = None,
    view_weights: dict[str, float] | None = None,
    low_conf_weight: float = 0.5,
    low_conf_sigma: float = 10.0,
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
            görmediği kısmı, bölgede ön fotoğrafın GÖRDÜĞÜ komşu texel'lerden doldurulur (yan foto rengi sızmaz;
            sabit koyu leke yok). Yakında görülen komşu yoksa NOSTRIL_RGB.
        timings: verilirse adım adım ms yazılır.
        low_conf_weight: toplam görünüm ağırlığı bunun altındaki texel'ler (hiçbir kameranın iyi görmediği
            çene altı, boyun) UV'de yumuşatılmış harmanla karıştırılır: yan görünümler orada sert el değiştirip
            dikiş bırakmasın. 0 = kapalı. Göz ve burun deliği texel'leri etkilenmez.
        low_conf_sigma: bu yumuşatmanın UV'deki genişliği (texel).
        view_weights: görünüm → ağırlık çarpanı (varsayılan 1; ör. video kareleri 0.5). Göz/burun deliği
            texel'leri zaten yalnızca `reference_view`'dan renk alır.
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
    skin_n = np.zeros(len(points), dtype=bool)  # delik bölgesinde ama gerçek çukur DEĞİL → ten rengi
    if nose is not None:
        nostril = np.isin(faces, np.asarray(nose)).all(1)[fid] & (normals[:, 1] < NOSTRIL_NY)
        front_only |= nostril
        if nostril_cavity:
            cav = nostril_cavity_vertices(vertices, faces, nose)
            cav_t = np.isin(faces, np.flatnonzero(cav)).all(1)[fid] & nostril
            if cav_t.any():  # çukur bulunamazsa eski davranış (tüm burun deliği bölgesi fotoğraftan)
                skin_n = nostril & ~cav_t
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
            if view != reference_view:
                w[front_only] = 0.0
            w[skin_n] = 0.0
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

    acc = np.zeros((len(points), 3))
    wsum = np.zeros(len(points))
    for view, w in weights.items():
        acc += w[:, None] * colors[view]
        wsum += w
    seen = wsum > 1e-8
    tex = np.zeros((S, S, 3))
    mask = np.zeros((S, S), dtype=bool)
    tex.reshape(-1, 3)[cov_idx[seen]] = acc[seen] / wsum[seen, None]
    mask.ravel()[cov_idx[seen]] = True
    if low_conf_weight > 0:
        _smooth_low_confidence(tex, wsum, seen & ~front_only, cov_idx, low_conf_weight, low_conf_sigma)
    out = fill_holes(tex, mask)
    if (nostril & ~seen).any():
        _fill_from_seen_neighbours(out, tex, cov_idx, nostril & seen & ~skin_n, nostril & ~seen & ~skin_n, NOSTRIL_RGB)
    if skin_n.any():  # delik çevresi: fotoğraftaki koyuluk çukurun dışına taşmasın → komşu ten rengi
        nose_faces = np.isin(faces, np.asarray(nose)).all(1)[fid]
        skin_src = nose_faces & ~nostril & seen
        fb = tex.reshape(-1, 3)[cov_idx[skin_src]].mean(0) if skin_src.any() else out.reshape(-1, 3)[cov_idx[skin_n]].mean(0)
        _fill_from_seen_neighbours(out, tex, cov_idx, skin_src, skin_n, fb, sigma=8.0)
    clock("blend_fill")

    return (out, mask) if return_mask else out


class _Clock:
    def __init__(self, sink: dict | None) -> None:
        self.sink, self.t = sink, time.perf_counter()

    def __call__(self, name: str) -> None:
        if self.sink is not None:
            now = time.perf_counter()
            self.sink[name] = round((now - self.t) * 1000)
            self.t = now


def _fill_from_seen_neighbours(out, tex, cov_idx, source, target, fallback, sigma: float = 6.0) -> None:
    """target texel'lerini, source texel'lerinin UV'de bulanık uzatılmış renginden doldurur (yerinde).

    Burun deliği bölgesinde ön fotoğrafın görmediği texel'ler eskiden sabit koyu renkle boyanıyordu; kanat
    yanlarında bu, ±45°'den keskin koyu leke olarak görünüyordu. Komşu ön-foto rengi delik kenarında koyu,
    yanlarda ten rengidir. Yakında source yoksa (den küçük) fallback renge karışır.
    """
    S = out.shape[0]
    m = np.zeros(S * S, dtype=np.float32)
    m[cov_idx[source]] = 1.0
    num = cv2.GaussianBlur((tex.reshape(-1, 3) * m[:, None]).reshape(S, S, 3).astype(np.float32), (0, 0), sigma).reshape(-1, 3)
    den = cv2.GaussianBlur(m.reshape(S, S), (0, 0), sigma).ravel()
    sel = cov_idx[target]
    near = den[sel]
    col = num[sel] / np.maximum(near, 1e-6)[:, None]
    alpha = np.clip(near / 0.05, 0.0, 1.0)[:, None]
    out.reshape(-1, 3)[sel] = np.clip(np.rint(alpha * col + (1 - alpha) * fallback), 0, 255).astype(np.uint8)


def _smooth_low_confidence(tex, wsum, eligible, cov_idx, threshold, sigma) -> None:
    """Düşük güvenli texel'lerde rengi UV'de yumuşatılmış harmanla karıştırır (yerinde).

    Kameraların yalnızca sıyırarak gördüğü bölgelerde normalleştirilmiş harmanlama, iki yan görünüm arasında
    bir texel içinde %100 → %0 el değiştirir (n·v = 0 kesimi) ve renk farkı dikiş olarak görünür.
    alpha = toplam ağırlık / eşik: iyi görülen texel'ler (alpha = 1) değişmez.
    """
    S = tex.shape[0]
    flat = tex.reshape(-1, 3)
    m = np.zeros(S * S, dtype=np.float32)
    m[cov_idx[eligible]] = 1.0
    num = cv2.GaussianBlur((flat * m[:, None]).reshape(S, S, 3).astype(np.float32), (0, 0), sigma).reshape(-1, 3)
    den = cv2.GaussianBlur(m.reshape(S, S), (0, 0), sigma).ravel()
    sel = cov_idx[eligible]
    alpha = np.clip(wsum[eligible] / threshold, 0.0, 1.0)[:, None]
    smooth = num[sel] / np.maximum(den[sel], 1e-6)[:, None]
    flat[sel] = alpha * flat[sel] + (1.0 - alpha) * smooth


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
