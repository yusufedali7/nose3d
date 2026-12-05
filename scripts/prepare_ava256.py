"""RealDenseFace-Ava256 (Hugging Face, CC-BY-NC-4.0) → run_test_set'in beklediği kişi klasörleri + gerçek FLAME.

Sahibi: B. Yalnızca DEĞERLENDİRME içindir (model eğitimi yok); veri ve çıktılar data/ altında kalır, git'e girmez.

Girdi (data/ava256/raw/, HF deposundaki düzen):
    Images/<kişi>.tar            images/<kare>/<kamera>.jpg (667×1024)
    registrations/<kişi>.npz     vertices_world (60, 5023, 3) mm, expression (60, 100), frame_ids (60,)
    metadata/cameras.json        kişi → kamera → K, R, t (X_cam = R·X_world + t)
Çıktı (data/ava256/subjects/<kişi>/):
    front.jpg, right45.jpg, left45.jpg, right90.jpg, left90.jpg   (kafaya göre açıya en yakın kameralar)
    gt.npz     vertices (5023, 3) METRE, takım çerçevesi (Y yukarı, Z öne, +X kişinin solu, orijin gözlerin ortası),
               frame_id, expression_norm
    meta.json  seçilen kare/kameralar, ölçülen yaw/pitch, K (asal nokta merkezde DEĞİL — not edildi)

Yön: kafa dönüşü, FLAME şablonundan gerçek mesh'e benzerlik Procrustes'i ile (alın + burun + göz bölgesi).
Yaw: kamera kişinin SAĞ yanağını görüyorsa (−X tarafı) negatif → right45 ≈ −45°, left45 ≈ +45° (landmarks.py kuralı).

Kullanım:
    backend/.venv/Scripts/python scripts/prepare_ava256.py [--raw data/ava256/raw] [--out data/ava256/subjects]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "backend" / "assets"
TARGETS = {"front": 0.0, "right45": -45.0, "left45": 45.0, "right90": -90.0, "left90": 90.0}
YAW_TOL, PITCH_MAX = 15.0, 20.0
ALIGN_MASKS = ("forehead", "nose", "eye_region")


def find_asset(name: str) -> Path:
    hits = [p for p in ASSETS.rglob(name) if "__MACOSX" not in p.parts]
    if len(hits) != 1:
        sys.exit(f"{name}: backend/assets altında {len(hits)} eşleşme (1 bekleniyordu)")
    return hits[0]


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """dst ≈ s·R·src + t (Umeyama)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a**2).sum(1).mean())
    return s, R, mu_d - s * R @ mu_s


def camera_angles(cam: dict, R_head: np.ndarray, origin_mm: np.ndarray) -> tuple[float, float]:
    """Kameranın kafa çerçevesindeki yönü → (yaw, pitch) derece."""
    C = -np.asarray(cam["R"]).T @ np.asarray(cam["t"])
    d = R_head.T @ (C - origin_mm)
    return float(np.degrees(np.arctan2(d[0], d[2]))), float(np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2]))))


def prepare_subject(raw: Path, out: Path, subject: str, cams_all: dict, template: np.ndarray, masks: dict) -> dict | None:
    reg = np.load(raw / "registrations" / f"{subject}.npz")
    frames, V_all, expr = reg["frame_ids"], reg["vertices_world"].astype(np.float64), reg["expression"]
    cams = cams_all[subject]
    align = np.unique(np.concatenate([masks[m] for m in ALIGN_MASKS]))
    eyes = np.concatenate([masks["left_eyeball"], masks["right_eyeball"]])

    with tarfile.open(raw / "Images" / f"{subject}.tar") as tar:
        members = {m.name: m for m in tar.getmembers() if m.name.startswith("images/") and m.name.endswith(".jpg")}
        per_frame: dict[str, list[str]] = {}
        for name in members:
            _, fr, cam = name.split("/")
            per_frame.setdefault(fr, []).append(cam[:-4])

        best = None
        for i in np.argsort(np.linalg.norm(expr, axis=1)):  # en nötr kareden başla
            fr = str(frames[i])
            V = V_all[i]
            _, R_head, _ = similarity(template[align], V[align])
            origin = V[eyes].mean(0)
            angles = {c: camera_angles(cams[c], R_head, origin) for c in per_frame.get(fr, []) if c in cams}
            pick = {}
            for view, target in TARGETS.items():
                ok = [(abs(y - target) + 0.5 * abs(p), c) for c, (y, p) in angles.items()
                      if abs(y - target) <= YAW_TOL and abs(p) <= PITCH_MAX]
                if ok:
                    pick[view] = min(ok)[1]
            if all(v in pick for v in ("front", "right45", "left45")):
                best = (i, fr, R_head, origin, angles, pick)
                break
        if best is None:
            print(f"[{subject}] ATLANDI — ön/±45° kamerası olan kare yok")
            return None

        i, fr, R_head, origin, angles, pick = best
        dst = out / subject
        dst.mkdir(parents=True, exist_ok=True)
        for view, cam in pick.items():
            (dst / f"{view}.jpg").write_bytes(tar.extractfile(members[f"images/{fr}/{cam}.jpg"]).read())

    gt = (V_all[i] - origin) @ R_head / 1000.0  # mm → m, takım çerçevesi
    np.savez(dst / "gt.npz", vertices=gt, frame_id=fr, expression_norm=float(np.linalg.norm(expr[i])))
    meta = {
        "subject": subject, "frame": fr, "expression_norm": round(float(np.linalg.norm(expr[i])), 2),
        "views": {v: {"camera": c, "yaw_deg": round(angles[c][0], 1), "pitch_deg": round(angles[c][1], 1),
                      "K": cams[c]["K"]} for v, c in pick.items()},
        "note": "Asal nokta görüntü merkezinde değil (K[0][2], K[1][2]); pipeline merkezi varsayar.",
        "source": "LinzhouLi/RealDenseFace-Ava256 (CC-BY-NC-4.0) — yalnızca değerlendirme",
    }
    (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    yaw = ", ".join(f"{v} {d['yaw_deg']:+.0f}°/{d['pitch_deg']:+.0f}°" for v, d in meta["views"].items())
    print(f"[{subject}] kare {fr} (ifade {meta['expression_norm']}) → {yaw}")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "ava256" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "ava256" / "subjects")
    args = ap.parse_args()

    with open(find_asset("flame2023_Open.pkl"), "rb") as fh:
        template = np.asarray(pickle.load(fh, encoding="latin1")["v_template"], dtype=np.float64)
    with open(find_asset("FLAME_masks.pkl"), "rb") as fh:
        masks = {k: np.asarray(v) for k, v in pickle.load(fh, encoding="latin1").items()}
    cams_all = json.loads((args.raw / "metadata" / "cameras.json").read_text(encoding="utf-8"))

    subjects = sorted(p.stem for p in (args.raw / "registrations").glob("*.npz"))
    done = [m for s in subjects if (m := prepare_subject(args.raw, args.out, s, cams_all, template, masks))]
    print(f"{len(done)}/{len(subjects)} kişi hazır → {args.out}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
