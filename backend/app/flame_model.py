"""FLAME 2023 Open yükleme (PyTorch).

Sahibi: A

Varlıklar backend/assets/ altında dosya ADIYLA aranır (klasör düzeni tahmin edilmez):
  flame2023_Open.pkl, FLAME_masks.pkl, mediapipe_landmark_embedding.npz,
  flame_uv.npz (vt, ft; FLAME_texture.npz'den yalnızca UV düzeni — istatistiksel doku KULLANILMAZ).
5023 vertex, metre, Y yukarı, Z öne, +X = kişinin solu. Vertex sırası FLAME sırasıdır ve korunur.
shapedirs: ilk 300 bileşen şekil (β), son 100 ifade (SUPR, metadata 'last_100').
Eklemler: 0 global, 1 boyun, 2 çene, 3 sol göz, 4 sağ göz (eksen-açı, radyan).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

NUM_VERTICES = 5023
NUM_SHAPE = 300
NUM_EXPR = 100
NUM_JOINTS = 5


def find_asset(asset_dir: Path, filename: str) -> Path:
    """`asset_dir` altında adıyla tek bir dosya bulur; yoksa veya birden fazlaysa hata verir."""
    hits = [p for p in Path(asset_dir).rglob(filename) if "__MACOSX" not in p.parts]
    if len(hits) != 1:
        raise FileNotFoundError(f"{filename}: {asset_dir} altında {len(hits)} eşleşme bulundu (1 bekleniyordu): {hits}")
    return hits[0]


def _load_pickle(path: Path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh, encoding="latin1")


def _rodrigues(rvec: torch.Tensor) -> torch.Tensor:
    """(N, 3) eksen-açı → (N, 3, 3) dönme matrisi."""
    angle = torch.linalg.norm(rvec + 1e-8, dim=1, keepdim=True)
    axis = rvec / angle
    c, s = torch.cos(angle)[:, :, None], torch.sin(angle)[:, :, None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)
    K = torch.stack([zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=1).view(-1, 3, 3)
    eye = torch.eye(3, dtype=rvec.dtype, device=rvec.device)[None]
    return eye + s * K + (1 - c) * (K @ K)


class FlameModel(torch.nn.Module):
    """FLAME modeli: şekil (β), ifade ve poz parametrelerinden mesh üretir."""

    def __init__(self, asset_dir: Path, device: str = "cuda") -> None:
        super().__init__()
        asset_dir = Path(asset_dir)
        d = _load_pickle(find_asset(asset_dir, "flame2023_Open.pkl"))
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731

        self.register_buffer("v_template", f32(d["v_template"]))
        self.register_buffer("shapedirs", f32(d["shapedirs"]))  # (5023, 3, 400)
        posedirs = np.asarray(d["posedirs"]).reshape(-1, d["posedirs"].shape[-1]).T  # (36, 15069)
        self.register_buffer("posedirs", f32(posedirs))
        self.register_buffer("J_regressor", f32(d["J_regressor"].toarray()))  # (5, 5023)
        self.register_buffer("lbs_weights", f32(d["weights"]))  # (5023, 5)
        parents = np.asarray(d["kintree_table"][0]).astype(np.int64)
        parents[0] = -1
        self.parents = parents.tolist()
        self._faces = np.asarray(d["f"]).astype(np.int64)
        self.register_buffer("faces_t", torch.as_tensor(self._faces))

        masks = _load_pickle(find_asset(asset_dir, "FLAME_masks.pkl"))
        self.masks = {k: np.asarray(v).astype(np.int64) for k, v in masks.items()}

        emb = np.load(find_asset(asset_dir, "mediapipe_landmark_embedding.npz"))
        self.mp_landmark_indices = emb["landmark_indices"].astype(np.int64)  # (105,) MediaPipe indeksleri
        self.register_buffer("lmk_faces", torch.as_tensor(self._faces[emb["lmk_face_idx"].astype(np.int64)]))
        self.register_buffer("lmk_bary", f32(emb["lmk_b_coords"]))

        assert self.v_template.shape == (NUM_VERTICES, 3)
        self.to(device)

    @property
    def device(self) -> torch.device:
        return self.v_template.device

    @property
    def nose_mask(self) -> np.ndarray:
        """Burun vertex indeksleri (FLAME_masks 'nose')."""
        return self.masks["nose"]

    @property
    def faces(self) -> np.ndarray:
        """(F, 3) üçgen indeksleri."""
        return self._faces

    def forward(self, shape=None, expression=None, pose=None, batch_size: int = 1):
        """(B, 5023, 3) vertex konumlarını (metre) döndürür.

        shape: (B, ≤300); expression: (B, ≤100); pose: (B, 5, 3) veya (B, 15) eksen-açı.
        Eksik parametreler sıfır kabul edilir.
        """
        B = next((t.shape[0] for t in (shape, expression, pose) if t is not None), batch_size)
        dev, dt = self.device, self.v_template.dtype
        betas = torch.zeros(B, NUM_SHAPE + NUM_EXPR, device=dev, dtype=dt)
        if shape is not None:
            betas[:, : shape.shape[1]] = shape
        if expression is not None:
            betas[:, NUM_SHAPE : NUM_SHAPE + expression.shape[1]] = expression
        pose = torch.zeros(B, NUM_JOINTS, 3, device=dev, dtype=dt) if pose is None else pose.reshape(B, NUM_JOINTS, 3)

        v_shaped = self.v_template[None] + torch.einsum("bl,vcl->bvc", betas, self.shapedirs)
        J = torch.einsum("jv,bvc->bjc", self.J_regressor, v_shaped)
        R = _rodrigues(pose.reshape(-1, 3)).view(B, NUM_JOINTS, 3, 3)
        eye = torch.eye(3, device=dev, dtype=dt)
        pose_feat = (R[:, 1:] - eye).reshape(B, -1)
        v_posed = v_shaped + (pose_feat @ self.posedirs).view(B, -1, 3)

        # Kinematik zincir
        rel_J = J.clone()
        rel_J[:, 1:] -= J[:, self.parents[1:]]
        T_local = torch.cat([torch.cat([R, rel_J[..., None]], dim=3),
                             torch.tensor([0, 0, 0, 1], device=dev, dtype=dt).expand(B, NUM_JOINTS, 1, 4)], dim=2)
        chain = [T_local[:, 0]]
        for i in range(1, NUM_JOINTS):
            chain.append(chain[self.parents[i]] @ T_local[:, i])
        T = torch.stack(chain, dim=1)
        T_rest = T[..., :3, 3] - torch.einsum("bjrc,bjc->bjr", T[..., :3, :3], J)
        T = torch.cat([T[..., :3, :3], T_rest[..., None]], dim=3)  # (B, J, 3, 4)

        W = torch.einsum("vj,bjrc->bvrc", self.lbs_weights, T)
        return torch.einsum("bvrc,bvc->bvr", W[..., :3], v_posed) + W[..., 3]

    def landmarks(self, vertices: torch.Tensor) -> torch.Tensor:
        """(B, 5023, 3) → (B, 105, 3) MediaPipe noktalarının FLAME yüzeyindeki karşılıkları.

        Sıra `self.mp_landmark_indices` ile aynıdır (MediaPipe 478 indeksleri).
        """
        tri = vertices[:, self.lmk_faces]  # (B, 105, 3, 3)
        return torch.einsum("blkc,lk->blc", tri, self.lmk_bary)

    def eye_midpoint(self, vertices: torch.Tensor) -> torch.Tensor:
        """(B, 3) iki göz küresi merkezinin ortası (takım orijini)."""
        l = vertices[:, self.masks["left_eyeball"]].mean(1)
        r = vertices[:, self.masks["right_eyeball"]].mean(1)
        return (l + r) / 2


def load_flame(asset_dir: Path, device: str = "cuda", warmup: bool = True) -> FlameModel:
    """Uygulama açılışında bir kez çağrılır (lifespan).

    warmup: sentetik bir mini fit çalıştırır (CUDA çekirdekleri/Adam ısınır) → ilk gerçek istek hızlı.
    """
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = FlameModel(asset_dir, device=device)
    if warmup:
        from app.fit import warmup_fit

        warmup_fit(model)
    return model


def load_uv_template(asset_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """FLAME UV şablonunu döndürür: (vt (5118, 2) OpenGL v-yukarı, ft (9976, 3))."""
    uv = np.load(find_asset(asset_dir, "flame_uv.npz"))
    return uv["vt"].astype(np.float64), uv["ft"].astype(np.int64)


def split_uv_seams(faces: np.ndarray, uv_faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UV dikişlerinde vertex çoğaltır, FLAME sırasını KORUYARAK.

    Çıkış vertex i < 5023 her zaman FLAME vertex i'dir; dikiş kopyaları sona eklenir.
    Returns:
        src: (N,) her çıkış vertex'inin FLAME indeksi (src[:5023] == arange(5023)).
        uv_idx: (N,) her çıkış vertex'inin vt indeksi.
        out_faces: (F, 3) çıkış yüzleri.
    """
    n = int(faces.max()) + 1
    first_uv = np.full(n, -1, dtype=np.int64)
    for g, t in zip(faces.ravel(), uv_faces.ravel()):
        if first_uv[g] < 0:
            first_uv[g] = t
    src, uv_idx = list(range(n)), first_uv.tolist()
    key_to_out = {(g, int(first_uv[g])): g for g in range(n)}
    out = np.empty(faces.size, dtype=np.int64)
    for i, (g, t) in enumerate(zip(faces.ravel().tolist(), uv_faces.ravel().tolist())):
        k = (g, t)
        if k not in key_to_out:
            key_to_out[k] = len(src)
            src.append(g)
            uv_idx.append(t)
        out[i] = key_to_out[k]
    return np.asarray(src), np.asarray(uv_idx), out.reshape(faces.shape)
