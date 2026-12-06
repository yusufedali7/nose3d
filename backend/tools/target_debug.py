"""Hedefe benzet doğrulama aracı (varlık gerektirir; çıktılar data/debug_target/ altına, git'e girmez).

1) face_anchors (ortalama FLAME kafasında, tahmin yok):
   - labrale_superius, endocanthion_l/r: MediaPipe→FLAME gömmesinden (mediapipe_landmark_embedding.npz) barycentric
     ağırlığı en büyük vertex.
   - glabella, menton: gömmede yok → geometrik kural (geometric_face_anchors; kural docs/target_match.md'de).
   --write ile nose_anchors.json'a "face_anchors" olarak yazar; aynı anda "profile_midline" (sagital profil:
   |x| < 2 mm, ön yüz, y −50…+80 mm; topoloji olduğu için her FLAME kafasında aynı vertex'ler) yazılır.
   Profil ölçümlerinin nasion'u ve glabellası bu profilden dinamik bulunur (nose_metrics.mesh_points).
2) Ortalama FLAME kafasında anchor + face_anchor noktalarını ön ve profil izdüşümde çizer → flame_front.png, flame_profile.png.
3) Fotoğraflar (--photos klasör): MP_POINTS noktalarını adlarıyla çizer → <ad>_mp.png; 2B ölçümleri yazdırır.
4) --model outputs/<id>: 3D ölçümlerle 2B ölçümleri karşılaştırır (tutarlılık raporu).

Kullanım (backend/ klasöründen):
  python -m tools.target_debug --photos ../data/test1 [--model outputs/<id>] [--write]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):  # Windows konsolu (cp1254) "→" basamıyor
    sys.stdout.reconfigure(encoding="utf-8")

from app import nose_metrics as nm  # noqa: E402
from app.flame_model import find_asset  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
ASSETS = BACKEND / "assets"
OUT = BACKEND.parent / "data" / "debug_target"
FACE_MP = {"labrale_superius": 0, "endocanthion_r": 133, "endocanthion_l": 362}
MIDLINE_FALLBACK_M = 0.002  # midline listesinde aday yoksa orta hat = |x| < 2 mm
GLABELLA_BAND_M = (0.008, 0.025)  # nasion'un 8–25 mm yukarısı


def face_anchor_candidates(faces: np.ndarray) -> dict[str, int | None]:
    emb = np.load(find_asset(ASSETS, "mediapipe_landmark_embedding.npz"))
    mp_idx = list(np.asarray(emb["landmark_indices"]).ravel())
    face_idx, bary = np.asarray(emb["lmk_face_idx"]).ravel(), np.asarray(emb["lmk_b_coords"])
    out: dict[str, int | None] = {}
    for name, mp in FACE_MP.items():
        if mp not in mp_idx:
            out[name] = None
            continue
        k = mp_idx.index(mp)
        tri = faces[face_idx[k]]
        out[name] = int(tri[int(np.argmax(bary[k]))])
    return out


def _midline_candidates(V: np.ndarray, midline: list[int], keep) -> list[int]:
    """Önce nose_anchors.json midline vertex'leri; koşulu sağlayan yoksa |x| < 2 mm olan tüm vertex'ler."""
    c = [i for i in midline if keep(i)]
    return c or [int(i) for i in np.where(np.abs(V[:, 0]) < MIDLINE_FALLBACK_M)[0] if keep(int(i))]


def geometric_face_anchors(V: np.ndarray, doc: dict, face_mask: set[int], labrale_superius: int) -> dict[str, int]:
    """glabella: orta hatta, nasion'un 8–25 mm yukarısındaki bantta en önde (max z) vertex.
    menton: orta hatta, ağız altında (y < labrale superius) ve FLAME 'face' maskesinde en alt (min y) vertex.
    Maske şartı: FLAME boyun içerir; maskesiz en alt orta hat noktası boyun tabanına düşer."""
    A, mid = doc["anchors"], doc["midline"]
    ny, ly = V[A["nasion"], 1], V[labrale_superius, 1]
    lo, hi = GLABELLA_BAND_M
    band = _midline_candidates(V, mid, lambda i: lo <= V[i, 1] - ny <= hi)
    chin = _midline_candidates(V, mid, lambda i: V[i, 1] < ly and i in face_mask)
    return {"glabella": max(band, key=lambda i: V[i, 2]), "menton": min(chin, key=lambda i: V[i, 1])}


def profile_midline(V: np.ndarray) -> list[int]:
    keep = (np.abs(V[:, 0]) < MIDLINE_FALLBACK_M) & (V[:, 2] > 0) & (V[:, 1] > -0.05) & (V[:, 1] < 0.08)
    return [int(i) for i in sorted(np.where(keep)[0], key=lambda i: V[i, 1])]


def draw_points(canvas_pts: dict[str, np.ndarray], cloud: np.ndarray, path: Path, size=900) -> None:
    allp = np.vstack([cloud, *canvas_pts.values()])
    lo, hi = allp.min(0), allp.max(0)
    s = 0.9 * size / max(hi - lo)
    off = (size - s * (hi - lo)) / 2

    def px(p):
        q = (p - lo) * s + off
        return int(q[0]), int(size - q[1])  # y yukarı → görüntü y aşağı

    img = np.full((size, size, 3), 255, np.uint8)
    for p in cloud:
        cv2.circle(img, px(p), 1, (190, 190, 190), -1)
    for name, p in canvas_pts.items():
        cv2.circle(img, px(p), 5, (0, 0, 220), -1)
        cv2.putText(img, name, (px(p)[0] + 6, px(p)[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    import torch

    from app.flame_model import FlameModel

    flame = FlameModel(ASSETS, device="cpu")
    with torch.no_grad():
        V = flame()
        V = (V - flame.eye_midpoint(V)[:, None])[0].numpy().astype(np.float64)
    faces = np.asarray(flame.faces)
    cand = face_anchor_candidates(faces)
    import pickle

    with open(find_asset(ASSETS, "FLAME_masks.pkl"), "rb") as fh:
        face_mask = set(np.asarray(pickle.load(fh, encoding="latin1")["face"]).tolist())
    cand.update(geometric_face_anchors(V, nm.load_anchors(), face_mask, cand["labrale_superius"]))
    assert V[cand["endocanthion_l"], 0] > 0 > V[cand["endocanthion_r"], 0], "+X = kişinin solu olmalı"
    print("face_anchors (gömme + geometrik kural):", cand)
    for k in ("glabella", "menton"):
        print(f"  {k} {cand[k]}: {np.round(V[cand[k]] * 1000, 1)} mm; nasion'a göre dy "
              f"{(V[cand[k], 1] - V[nm.load_anchors()['anchors']['nasion'], 1]) * 1000:+.1f} mm")
    if a.write and all(v is not None for v in cand.values()):
        doc = json.loads(nm.ANCHORS_PATH.read_text(encoding="utf-8"))
        doc["face_anchors"] = {k: int(cand[k]) for k in nm.FACE_ANCHOR_NAMES}
        doc["profile_midline"] = profile_midline(V)
        nm.ANCHORS_PATH.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        nm.load_anchors.cache_clear()
        print("nose_anchors.json güncellendi")

    doc = json.loads(nm.ANCHORS_PATH.read_text(encoding="utf-8"))
    named = {**doc["anchors"], **{k: v for k, v in (doc.get("face_anchors") or cand).items() if v is not None}}
    near = np.where((np.abs(V[:, 0]) < 0.07) & (V[:, 1] > -0.13) & (V[:, 1] < 0.04))[0]
    draw_points({k: V[i][[0, 1]] for k, i in named.items()}, V[near][:, [0, 1]], OUT / "flame_front.png")
    prof = {k: V[i][[2, 1]] for k, i in named.items() if not k.endswith("_r") and k not in ("nasion", "glabella")}
    if "face_anchors" in doc:
        nm.load_anchors.cache_clear()
        pts, _, unreliable = nm.mesh_points(V)
        prof["nasion (dinamik)"] = pts["nasion"][[2, 1]]
        prof["glabella (profil)"] = pts["glabella_profile"][[2, 1]]
        pm = doc.get("profile_midline") or []
        print("dinamik nasion (mm):", np.round(pts["nasion"] * 1000, 1), "| profil glabella (mm):",
              np.round(pts["glabella_profile"] * 1000, 1), "| güvenilmez:", unreliable or "yok")
        print("ortalama FLAME ölçümleri:", {k: (round(m.value, 3), "güvenilir" if m.reliable else "GÜVENİLMEZ")
                                           for k, m in nm.from_mesh(V).items()})
        cloud = np.vstack([V[near][:, [2, 1]], V[pm][:, [2, 1]]]) if pm else V[near][:, [2, 1]]
    else:
        cloud = V[near][:, [2, 1]]
    draw_points(prof, cloud, OUT / "flame_profile.png")

    mesh_m = None
    if a.model:
        Vm = np.load(a.model / "base_vertices.npy")
        mesh_m = nm.from_mesh(Vm)
        print("model ölçümleri:", {k: round(m.value, 3) for k, m in mesh_m.items()})

    if a.photos:
        from app.landmarks import Landmarks, load_image

        lm = Landmarks(ASSETS)
        for p in sorted(a.photos.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".heic", ".webp"):
                continue
            img = load_image(p)
            det = lm.detect(img)
            if det is None:
                print(p.name, "yüz yok")
                continue
            vis = np.ascontiguousarray(img[..., ::-1]).copy()
            r = max(3, round(max(vis.shape[:2]) / 300))
            for name, idx in nm.MP_POINTS.items():
                for j, i in enumerate(idx if isinstance(idx, tuple) else (idx,)):
                    x, y = det.points478[i]
                    lab = name + ("" if not isinstance(idx, tuple) else ("_r" if j == 0 else "_l"))
                    cv2.circle(vis, (round(x), round(y)), r, (0, 0, 255), -1)
                    cv2.putText(vis, lab, (round(x) + r, round(y) - r), cv2.FONT_HERSHEY_SIMPLEX, r / 8, (255, 255, 0), max(1, r // 3))
            for i in nm.MP_DORSUM:
                cv2.circle(vis, tuple(np.round(det.points478[i]).astype(int)), max(2, r // 2), (0, 255, 0), -1)
            OUT.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / f"{p.stem}_mp.png"), vis)
            view = "profile" if abs(det.yaw) >= 30 else "front"
            ms = nm.from_detection(det.points478, det.yaw, view)
            print(f"{p.name}: yaw {det.yaw:.1f} → {view}:",
                  {k: (round(m.value, 3) if m.value is not None else None) for k, m in ms.items()})
            if mesh_m:
                for k, m in ms.items():
                    if m.value is not None:
                        print(f"   {k}: foto {m.value:.3f}  model {mesh_m[k].value:.3f}  fark {m.value - mesh_m[k].value:+.3f}")


if __name__ == "__main__":
    main()
