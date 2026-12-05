"""UV doku pişirme: fotoğraflar → FLAME UV haritası (saf NumPy, nvdiffrast yok).

Sahibi: B

v1 (bu dosya): her texel → 3D nokta → kameraya izdüşüm → bilineer renk örnekleme.
Görünürlük: interpolasyonlu vertex normali · kamera yönü > 0 (z-buffer v2'de).
Birden fazla görünüm verilirse ağırlık = max(0, n·v)^k ile harmanlanır.

Kurallar:
- Doku görüntüsünde satır 0 = v=1 (OBJ/trimesh kuralı; GLB'ye yazarken trimesh çevirir).
- Kamera kuralı = fit.Camera (A), OpenCV: X_cv = R·X_head + t (x sağ, y aşağı, z ileri),
  u = W/2 + f·x/z, v = H/2 + f·y/z; z > 0 kameranın önü. X_head: fit çerçevesi (ölçeksiz).
- Üçgenler dışa bakan CCW sarımda olmalı (glTF ile aynı).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_SKIN_RGB = np.array([190.0, 150.0, 130.0])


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
):
    """Fotoğraflardan (size, size, 3) uint8 RGB doku üretir.

    Args:
        vertices: (V, 3) metre (FLAME sırası).
        faces: (F, 3) vertex indeksleri.
        uv: (U, 2) UV koordinatları.
        uv_faces: (F, 3) UV indeksleri (faces ile aynı sırada).
        images: görünüm → HxWx3 RGB uint8. v1'de genelde yalnızca "front".
        cameras: görünüm → R, t, focal, image_size alanları olan nesne (fit.Camera).
        size: doku çözünürlüğü; `raster` verilirse onun boyutu kullanılır.
        raster: önceden hesaplanmış `rasterize_uv` sonucu (hız için).
        k: n·v üssü; büyüdükçe dik bakan görünüm baskınlaşır.
        return_mask: True ise (doku, gerçek renk alan texel maskesi) döndürür.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if raster is None:
        raster = rasterize_uv(uv, uv_faces, size)
    S = raster.size

    covered = raster.face_id >= 0
    fid = raster.face_id[covered]
    b = raster.bary[covered].astype(np.float64)
    tri_faces = faces[fid]
    points = np.einsum("nk,nkj->nj", b, vertices[tri_faces])
    vn = vertex_normals(vertices, faces)
    normals = np.einsum("nk,nkj->nj", b, vn[tri_faces])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    acc = np.zeros((points.shape[0], 3))
    wsum = np.zeros(points.shape[0])
    for view, img in images.items():
        cam = cameras.get(view)
        if cam is None or img is None:
            continue
        xy, depth = project_points(points, cam)
        dirs = camera_center(cam) - points
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        ndv = np.einsum("nj,nj->n", normals, dirs)
        H, W = img.shape[:2]
        valid = (depth > 0) & (ndv > 0) & (xy[:, 0] >= 0) & (xy[:, 0] <= W - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= H - 1)
        if not valid.any():
            continue
        w = np.where(valid, np.clip(ndv, 0, 1) ** k, 0.0)
        acc[valid] += w[valid, None] * sample_bilinear(img[..., :3], xy[valid])
        wsum += w

    tex = np.zeros((S, S, 3))
    mask = np.zeros((S, S), dtype=bool)
    seen = wsum > 1e-8
    cov_idx = np.flatnonzero(covered.ravel())
    tex.reshape(-1, 3)[cov_idx[seen]] = acc[seen] / wsum[seen, None]
    mask.ravel()[cov_idx[seen]] = True

    out = fill_holes(tex, mask)
    return (out, mask) if return_mask else out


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
