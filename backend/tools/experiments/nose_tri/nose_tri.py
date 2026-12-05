"""Burun üçgenleme iyileştirmesi (prototip): MediaPipe burun noktalarının YALNIZCA 2B konumları + fit kameraları."""

from __future__ import annotations

import logging
import time

import numpy as np
import torch

from app.nose_refine import NoseBand, optimize_band

log = logging.getLogger(__name__)

MP_NOSE: list[int] = []  # select_indices ile seçilip sabitlenecek
MIN_VIEWS = 2
MAX_REPROJ_FACE = 0.015  # görünüm başına izdüşüm hatası sınırı (yüz boyutunun oranı)
MIN_COS = 0.25  # yüzey normali · bakış yönü: bundan küçükse kontur/sıyırma → güvenilmez
VIS_TOL_M = 0.0015
MIN_POINTS = 12
HUBER_M = 0.001
W_DATA = 2e5


# ----------------------------------------------------------------------------- geometri
def cam_center(cam) -> np.ndarray:
    return -cam.R.T @ cam.t


def pixel_rays(cam, uv: np.ndarray) -> np.ndarray:
    H, W = cam.image_size
    d = np.stack([(uv[:, 0] - W / 2) / cam.focal, (uv[:, 1] - H / 2) / cam.focal, np.ones(len(uv))], 1) @ cam.R
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def ray_mesh(V: np.ndarray, F: np.ndarray, o: np.ndarray, d: np.ndarray):
    """Möller–Trumbore, tüm ışın × üçgen. o (3,) ya da (N,3); d (N,3). → (tri, bary(N,3), t) en yakın; ıska −1."""
    o = np.broadcast_to(o, d.shape)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = B - A, C - A  # (T,3)
    p = np.cross(d[:, None], e2[None])  # (N,T,3)
    det = (p * e1[None]).sum(-1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o[:, None] - A[None]
    u = (s * p).sum(-1) * inv
    q = np.cross(s, e1[None])
    v = (d[:, None] * q).sum(-1) * inv
    t = (q * e2[None]).sum(-1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    t = np.where(hit, t, np.inf)
    j = t.argmin(1)
    n = np.arange(len(d))
    tt = t[n, j]
    uu, vv = u[n, j], v[n, j]
    tri = np.where(np.isfinite(tt), j, -1)
    return tri, np.stack([1 - uu - vv, uu, vv], 1), tt


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def visible(V, F, vn, X: np.ndarray, Fidx: np.ndarray, bary: np.ndarray, cam) -> np.ndarray:
    """Yüzey noktası X kamerada görünür mü: ilk ışın kesişimi X'te VE normal kameraya yeterince dönük."""
    C = cam_center(cam)
    d = X - C
    dist = np.linalg.norm(d, axis=1)
    d = d / dist[:, None]
    _, _, t = ray_mesh(V, F, C, d)
    n = (vn[F[Fidx]] * bary[:, :, None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    cos = -(n * d).sum(1)
    return (np.abs(t - dist) < VIS_TOL_M) & (cos > MIN_COS)


# ----------------------------------------------------------------------------- üçgenleme
def proj_matrix(cam) -> np.ndarray:
    H, W = cam.image_size
    K = np.array([[cam.focal, 0, W / 2], [0, cam.focal, H / 2], [0, 0, 1]])
    return K @ np.hstack([cam.R, cam.t[:, None]])


def triangulate(cams: list, uvs: list[np.ndarray], gn_steps: int = 5) -> np.ndarray:
    """DLT + Gauss-Newton (izdüşüm hatası). cams: k kamera, uvs: k (2,) nokta."""
    A = []
    for cam, (u, v) in zip(cams, uvs):
        P = proj_matrix(cam)
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    X = X[:3] / X[3]
    obs = np.array(uvs)
    for _ in range(gn_steps):
        r, J = [], []
        for cam, o in zip(cams, obs):
            Xc = cam.R @ X + cam.t
            u = cam.focal * Xc[:2] / Xc[2]
            H, W = cam.image_size
            r.append(u + np.array([W / 2, H / 2]) - o)
            dXc = np.array([[1 / Xc[2], 0, -Xc[0] / Xc[2] ** 2], [0, 1 / Xc[2], -Xc[1] / Xc[2] ** 2]]) * cam.focal
            J.append(dXc @ cam.R)
        r, J = np.concatenate(r), np.vstack(J)
        X = X - np.linalg.lstsq(J, r, rcond=None)[0]
    return X


# ----------------------------------------------------------------------------- ana akış
def correspondences(V, F, cam_front, uv_front: np.ndarray, faces_sub: np.ndarray):
    """Ön görünüm 2B → fit yüzeyinde (üçgen, barisentrik). Burun bandı dışına düşen → −1."""
    tri, bary, t = ray_mesh(V, F[faces_sub], cam_center(cam_front), pixel_rays(cam_front, uv_front))
    ftri = np.where(tri >= 0, faces_sub[np.maximum(tri, 0)], -1)
    return ftri, bary


def build_targets(V, F, dets: dict, cams: dict, idx: list[int], faces_sub: np.ndarray, views: list[str],
                  report: dict | None = None):
    """Her MP noktası için: yüzey yazışması + çok görünümlü üçgenleme. → (ftri, bary, X, n_views, reproj)."""
    vn = vertex_normals(V, F)
    uv0 = dets["front"].points478[idx]
    ftri, bary = correspondences(V, F, cams["front"], uv0, faces_sub)
    ok = ftri >= 0
    S = np.where(ok[:, None], (V[F[np.maximum(ftri, 0)]] * bary[:, :, None]).sum(1), np.nan)
    vis = {}
    for v in views:
        if v in dets and v in cams:
            vis[v] = np.zeros(len(idx), bool)
            vis[v][ok] = visible(V, F, vn, S[ok], ftri[ok], bary[ok], cams[v])
    X = np.full((len(idx), 3), np.nan)
    nviews = np.zeros(len(idx), int)
    reproj = np.full(len(idx), np.inf)
    for k in np.where(ok)[0]:
        vs = [v for v in vis if vis[v][k]]
        if len(vs) < MIN_VIEWS:
            continue
        cs = [cams[v] for v in vs]
        us = [dets[v].points478[idx[k]] for v in vs]
        Xk = triangulate(cs, us)
        e = max(np.linalg.norm(c.project(Xk[None])[0] - u) / face_size(dets[v]) for c, u, v in zip(cs, us, vs))
        X[k], nviews[k], reproj[k] = Xk, len(vs), e
    use = np.isfinite(reproj) & (reproj < MAX_REPROJ_FACE)
    if report is not None:
        report.update(n_candidates=len(idx), n_surface=int(ok.sum()), n_triangulated=int(np.isfinite(reproj).sum()),
                      n_used=int(use.sum()), views={v: int(m.sum()) for v, m in vis.items()})
    return ftri, bary, X, use


def face_size(det) -> float:
    p = det.points105
    return float(np.linalg.norm(p.max(0) - p.min(0)))


def refine(flame, V0: np.ndarray, dets: dict, cams: dict, idx: list[int], views: list[str] | None = None,
           report: dict | None = None, steps: int = 150, w_data: float = W_DATA) -> np.ndarray:
    t0 = time.perf_counter()
    rep = {} if report is None else report
    F = np.asarray(flame.faces)
    band = NoseBand(flame, V0, flame.masks["nose"])
    faces_sub = np.where(np.isin(F, band.idx).all(1))[0]
    views = views or [v for v in dets if v in cams]
    ftri, bary, X, use = build_targets(V0, F, dets, cams, idx, faces_sub, views, rep)
    if use.sum() < MIN_POINTS:
        rep.update(skipped=True, reason=f"az nokta ({int(use.sum())} < {MIN_POINTS})",
                   ms=round((time.perf_counter() - t0) * 1000))
        return V0
    dev = flame.device
    Ft = torch.as_tensor(F[ftri[use]], device=dev)
    bt = torch.as_tensor(bary[use], dtype=torch.float32, device=dev)
    Xt = torch.as_tensor(X[use], dtype=torch.float32, device=dev)

    def data_fn(V):
        S = (V[Ft] * bt[:, :, None]).sum(1)
        d = (S - Xt).norm(dim=1)
        h = torch.where(d < HUBER_M, 0.5 * d**2, HUBER_M * (d - 0.5 * HUBER_M))
        return w_data * h.mean()

    V0t = torch.as_tensor(V0, dtype=torch.float32, device=dev)
    V, _ = optimize_band(V0t, band, data_fn, steps=steps)
    V = V.cpu().numpy().astype(np.float64)
    S0 = (V0[F[ftri[use]]] * bary[use][:, :, None]).sum(1)
    S1 = (V[F[ftri[use]]] * bary[use][:, :, None]).sum(1)
    rep.update(skipped=False, dist_before_mm=float(1000 * np.linalg.norm(S0 - X[use], axis=1).mean()),
               dist_after_mm=float(1000 * np.linalg.norm(S1 - X[use], axis=1).mean()),
               max_offset_mm=float(1000 * np.linalg.norm(V - V0, axis=1).max()),
               ms=round((time.perf_counter() - t0) * 1000))
    return V
