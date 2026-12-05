"""Tek komutla uçtan uca kontrol: varlıklar → embedding doğrulama → pytest → sunucu → /reconstruct → çıktılar.

Sahibi: B

Kullanım (repo kökünden, backend venv'iyle):
    backend/.venv/Scripts/python scripts/smoke_e2e.py                 # embedding'i assets/ veya data/ altında arar
    backend/.venv/Scripts/python scripts/smoke_e2e.py --embedding D:/indirilen/mediapipe_landmark_embedding.npz
    backend/.venv/Scripts/python scripts/smoke_e2e.py --in data/dev --skip-pytest

Embedding backend/assets/ altında yoksa --embedding yolundan ya da data/ altında adıyla bulunup
backend/assets/flame/ içine KOPYALANIR (git'e girmez). Çıktılar backend/outputs/smoke_<zaman>/ altına yazılır.
Çıkış kodu: 0 = hepsi GEÇTİ, 1 = en az bir KALDI.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
ASSETS = BACKEND / "assets"
EMBEDDING = "mediapipe_landmark_embedding.npz"
REQUIRED_ASSETS = ("flame2023_Open.pkl", "FLAME_masks.pkl", "face_landmarker.task", "flame_uv.npz", EMBEDDING)
NUM_MP = 478  # MediaPipe Face Landmarker nokta sayısı

sys.path.insert(0, str(BACKEND))

RESULTS: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"[{'GEÇTİ' if ok else 'KALDI'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return ok


def find_one(base: Path, name: str) -> list[Path]:
    return sorted(p for p in base.rglob(name) if "__MACOSX" not in p.parts) if base.exists() else []


# ----------------------------------------------------------------------------- 1. varlıklar
def ensure_assets(embedding_arg: Path | None) -> bool:
    hits = find_one(ASSETS, EMBEDDING)
    if not hits:
        src = [embedding_arg] if embedding_arg else find_one(ROOT / "data", EMBEDDING)
        src = [p for p in src if p and p.exists()]
        if len(src) == 1:
            dst = ASSETS / "flame" / EMBEDDING
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src[0], dst)
            print(f"embedding kopyalandı: {src[0]} → {dst}")
        elif len(src) > 1:
            return report("embedding konumu", False, f"birden fazla aday, --embedding ile seç: {src}")
    if not find_one(ASSETS, "flame_uv.npz") and find_one(ASSETS, "FLAME_texture.npz"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_flame_uv.py")], check=False)

    ok = True
    for name in REQUIRED_ASSETS:
        hits = find_one(ASSETS, name)
        if len(hits) != 1:
            ok = False
            print(f"  {name}: {'YOK' if not hits else f'{len(hits)} kopya (1 olmalı): {hits}'}")
    return report("varlıklar (backend/assets/, adıyla)", ok, "" if ok else "eksik/çift dosya var")


# ----------------------------------------------------------------------------- 2. embedding
def validate_embedding(path: Path, faces: np.ndarray, face_mask: np.ndarray | None = None) -> list[str]:
    """A'nın flame_model.py'sinin okuduğu biçim: landmark_indices (N,), lmk_face_idx (N,), lmk_b_coords (N, 3).
    Sorun listesi döndürür (boş = geçerli)."""
    problems: list[str] = []
    with np.load(path) as z:
        keys = set(z.files)
        need = {"landmark_indices", "lmk_face_idx", "lmk_b_coords"}
        if need - keys:
            return [f"eksik anahtar: {sorted(need - keys)} (var: {sorted(keys)})"]
        li, fi, bc = z["landmark_indices"], z["lmk_face_idx"], z["lmk_b_coords"]
    n = len(li)
    if li.ndim != 1 or fi.shape != (n,) or bc.shape != (n, 3):
        return [f"biçim uyuşmuyor: landmark_indices {li.shape}, lmk_face_idx {fi.shape}, lmk_b_coords {bc.shape}"]
    if not np.issubdtype(li.dtype, np.integer) or not np.issubdtype(fi.dtype, np.integer):
        problems.append(f"indeksler tam sayı değil: {li.dtype}, {fi.dtype}")
    if li.min() < 0 or li.max() >= NUM_MP:
        problems.append(f"landmark_indices 0–{NUM_MP - 1} dışında: [{li.min()}, {li.max()}]")
    if len(np.unique(li)) != n:
        problems.append("landmark_indices tekrar eden değer içeriyor")
    if fi.min() < 0 or fi.max() >= len(faces):
        problems.append(f"lmk_face_idx 0–{len(faces) - 1} dışında: [{fi.min()}, {fi.max()}] (FLAME yüz sayısı {len(faces)})")
    if not np.isfinite(bc).all():
        problems.append("lmk_b_coords sonlu değil")
    elif np.abs(bc.sum(1) - 1).max() > 1e-3 or bc.min() < -0.05 or bc.max() > 1.05:
        problems.append(f"barisentrik değil: satır toplamı sapması {np.abs(bc.sum(1) - 1).max():.2e}, aralık [{bc.min():.3f}, {bc.max():.3f}]")
    if face_mask is not None and not problems:
        on_face = np.isin(faces[fi], face_mask).any(1).mean()
        if on_face < 0.9:
            problems.append(f"noktaların yalnızca %{100 * on_face:.0f}'i FLAME yüz maskesinde (≥ %90 beklenir)")
    return problems


def check_embedding() -> bool:
    import pickle

    emb = find_one(ASSETS, EMBEDDING)
    pkl, masks = find_one(ASSETS, "flame2023_Open.pkl"), find_one(ASSETS, "FLAME_masks.pkl")
    if len(emb) != 1 or len(pkl) != 1:
        return report("embedding biçimi", False, "embedding veya FLAME pkl yok")
    with open(pkl[0], "rb") as fh:
        faces = np.asarray(pickle.load(fh, encoding="latin1")["f"], dtype=np.int64)
    face_mask = None
    if masks:
        with open(masks[0], "rb") as fh:
            face_mask = np.asarray(pickle.load(fh, encoding="latin1").get("face", []))
    problems = validate_embedding(emb[0], faces, face_mask if face_mask is not None and len(face_mask) else None)
    with np.load(emb[0]) as z:
        n = len(z["landmark_indices"]) if "landmark_indices" in z.files else 0
    return report("embedding biçimi", not problems, "; ".join(problems) or f"{n} nokta, FLAME {len(faces)} yüz")


# ----------------------------------------------------------------------------- 3. pytest
def run_pytest() -> bool:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings"], cwd=BACKEND,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    summary = next((ln for ln in reversed(lines) if " passed" in ln or " failed" in ln or " error" in ln), "çıktı yok")
    failed = [ln.split(" - ")[0] for ln in lines if ln.startswith(("FAILED", "ERROR"))]
    return report("pytest (backend/)", r.returncode == 0, summary + (f" | {failed[:5]}" if failed else ""))


# ----------------------------------------------------------------------------- 4–6. sunucu + /reconstruct
def wait_health(url: str, timeout: float) -> dict | None:
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001 — sunucu henüz açılmadı
            time.sleep(1)
    return None


def inspect_outputs(out: Path, allow_stub: bool) -> None:
    import trimesh

    from app.export import validate_nose_regions

    people = sorted(p for p in out.iterdir() if p.is_dir())
    timing = (out / "timing.csv").read_text(encoding="utf-8") if (out / "timing.csv").exists() else ""
    report("run_test_set çıktısı", bool(people) and bool(timing), f"{len(people)} kişi, timing.csv {'var' if timing else 'YOK'}")
    for p in people:
        resp = json.loads((p / "response.json").read_text(encoding="utf-8"))
        warns = resp.get("warnings", [])
        hata = [w for w in warns if w.startswith("HATA")]
        stub = [w for w in warns if w.startswith("STUB")]
        report(f"{p.name}: uyarılar", not hata and (allow_stub or not stub),
               f"HATA {len(hata)}, STUB {len(stub)}" + (f" | {(hata + stub)[:3]}" if hata or stub else ""))
        mesh = trimesh.load(p / "head.glb", process=False, force="mesh")
        tex = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
        height = float(np.ptp(mesh.vertices[:, 1]))
        report(f"{p.name}: GLB", len(mesh.vertices) >= 5023 and tex is not None and 0.15 <= height <= 0.40,
               f"{len(mesh.vertices)} vertex, doku {'gömülü' if tex is not None else 'YOK'}, yükseklik {height:.3f} m")
        regions = json.loads((p / "nose_regions.json").read_text(encoding="utf-8"))
        try:
            validate_nose_regions(regions)
            ok, why = len(regions["tools"]) == 12, ""
        except ValueError as e:
            ok, why = False, str(e).splitlines()[1] if "\n" in str(e) else str(e)
        report(f"{p.name}: nose_regions.json", ok, f"{len(regions.get('tools', []))} araç" + (f" | {why}" if why else ""))
        dbg = BACKEND / "outputs" / resp["model_id"] / "debug"
        pngs = sorted(x.name for x in dbg.glob("*.png")) if dbg.exists() else []
        report(f"{p.name}: debug görselleri", any(n.endswith("_mesh.png") for n in pngs), f"{dbg} → {pngs}")
        steps = resp.get("steps_ms", {})
        report(f"{p.name}: süre", resp.get("elapsed_ms", 1e9) < 600_000,
               f"toplam {resp.get('elapsed_ms')} ms | " + ", ".join(f"{k} {v}" for k, v in steps.items()))


def run_e2e(data_in: Path, port: int, allow_stub: bool) -> None:
    people = [p for p in sorted(data_in.iterdir()) if p.is_dir()] if data_in.exists() else []
    if not people:
        report("uçtan uca", False, f"fotoğraf klasörü yok: {data_in}/<kişi>/front.jpg, right45.jpg, left45.jpg")
        return
    url = f"http://127.0.0.1:{port}"
    out = BACKEND / "outputs" / f"smoke_{datetime.now():%Y%m%d-%H%M%S}"
    log_path = out.with_suffix(".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NOSE3D_DEBUG="1")
    with open(log_path, "w", encoding="utf-8") as log:
        srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                               cwd=BACKEND, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            t0 = time.time()
            health = wait_health(url, timeout=180)
            if not report("sunucu açılışı", health is not None, f"{time.time() - t0:.0f} sn, /health {health} | log {log_path}"):
                return
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_test_set.py"), "--in", str(data_in),
                                "--out", str(out), "--url", url, "--yes"], capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(r.stdout.strip())
            inspect_outputs(out, allow_stub)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", type=Path, help="mediapipe_landmark_embedding.npz yolu (assets'te yoksa kopyalanır)")
    ap.add_argument("--in", dest="data_in", type=Path, default=ROOT / "data" / "dev", help="kişi klasörleri")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--allow-stub", action="store_true", help="STUB uyarılarını hata sayma (yalnızca tesisat denemesi)")
    args = ap.parse_args()

    assets_ok = ensure_assets(args.embedding)
    if find_one(ASSETS, EMBEDDING):
        check_embedding()
    if not args.skip_pytest:
        run_pytest()
    if assets_ok or args.allow_stub:
        run_e2e(args.data_in, args.port, args.allow_stub)
    else:
        report("uçtan uca", False, "varlıklar eksik; tesisat denemesi için --allow-stub")

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nÖZET: {len(RESULTS) - len(failed)}/{len(RESULTS)} GEÇTİ" + (f" | KALDI: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
