"""Sağlamlık turu: her kişi klasörü → /reconstruct (sunucu) + görünüm başına MediaPipe yaw ve fit px hatası.

Sahibi: A. Kullanım (backend/ içinden, sunucu çalışırken):
    python tools/robustness.py ../data/dev --out ../debug/robustness [--url http://127.0.0.1:8000]

Çıktı (commit EDİLMEZ — yüz içerir): <out>/<kişi>_views.jpg (üst: fotoğraf, alt: GLB render; sağ90 … sol90),
<out>/<kişi>_<görünüm>_overlay.png (fit overlay), <out>/report.md + report.json.
Kapı: her kişi dokulu model, < 10 s, çökme yok (çıkış kodu 0/2).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from app import fit as fit_mod  # noqa: E402
from app import landmarks as lm_mod  # noqa: E402
from app.flame_model import load_flame  # noqa: E402
from app.main import ASSETS_DIR, MAX_SIDE_PX, decode_image  # noqa: E402
from run_test_set import IMAGE_EXTS, VIDEO_EXTS, encode_multipart, map_views  # noqa: E402


def find_inputs(person_dir: Path) -> dict[str, Path]:
    """Kişi klasörü → {görünüm: dosya}; ad eşlemesi B'nin run_test_set.map_views'u (Türkçe/İngilizce adlar)."""
    media = sorted(p for p in person_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS)
    return map_views(media)[0]

VIEWS = (("right90", 90), ("right45", 45), ("front", 0), ("left45", -45), ("left90", -90))
GATE_MS = 10_000
H, W, F = 640, 480, 1100.0


def render_glb(glb: Path, yaw: float) -> np.ndarray:
    """Dokulu GLB'nin yazılım rasterı (BGR). yaw > 0: kişinin sağ yanağı görünür (right45/right90 fotoğrafı gibi)."""
    import trimesh
    from scipy.spatial.transform import Rotation

    m = trimesh.load(glb, force="mesh", process=False)
    V, Fc, UV = np.asarray(m.vertices), np.asarray(m.faces), np.asarray(m.visual.uv)
    tex = np.asarray(m.visual.material.baseColorTexture.convert("RGB")).astype(np.float32)
    T = tex.shape[0]
    R = Rotation.from_euler("YXZ", [yaw, 0, 0], degrees=True).as_matrix()
    Xc = V @ R.T + np.array([0, 0.01, -0.6])
    d = -Xc[:, 2]
    uv = np.stack([W / 2 + F * Xc[:, 0] / d, H / 2 - F * Xc[:, 1] / d], 1)
    img = np.full((H, W, 3), 235.0, np.float32)
    zb = np.full((H, W), np.inf)
    for tri in Fc:
        p, z = uv[tri], d[tri]
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [W - 1, H - 1])
        if x0 > x1 or y0 > y1:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        Tm = np.array([[p[0, 0] - p[2, 0], p[1, 0] - p[2, 0]], [p[0, 1] - p[2, 1], p[1, 1] - p[2, 1]]])
        if abs(np.linalg.det(Tm)) < 1e-9:
            continue
        ab = np.linalg.solve(Tm, np.stack([xs.ravel() - p[2, 0], ys.ravel() - p[2, 1]]))
        b = np.vstack([ab, 1 - ab.sum(0)])
        ins = (b >= -1e-6).all(0)
        if not ins.any():
            continue
        b = b[:, ins]
        zz = b.T @ z
        px, py = xs.ravel()[ins].astype(int), ys.ravel()[ins].astype(int)
        c = zz < zb[py, px]
        px, py, zz, b = px[c], py[c], zz[c], b[:, c]
        zb[py, px] = zz
        t = b.T @ UV[tri]
        img[py, px] = tex[np.clip(((1 - t[:, 1]) * T).astype(int), 0, T - 1), np.clip((t[:, 0] * T).astype(int), 0, T - 1)]
    return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)


def photo_tile(rgb: np.ndarray | None) -> np.ndarray:
    if rgb is None:
        return np.full((H, W, 3), 235, np.uint8)
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    s = H / im.shape[0]
    im = cv2.resize(im, (round(im.shape[1] * s), H), interpolation=cv2.INTER_AREA)
    x = max((im.shape[1] - W) // 2, 0)
    im = im[:, x:x + W]
    pad = W - im.shape[1]
    return cv2.copyMakeBorder(im, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(235, 235, 235))


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return img


def _server_image(path: Path) -> np.ndarray | None:
    """main._read_images ile aynı: çöz, uzun kenarı MAX_SIDE_PX'e küçült."""
    rgb = decode_image(path.read_bytes())
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    s = MAX_SIDE_PX / max(h, w)
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb


def post_reconstruct(url: str, files: dict[str, Path]) -> tuple[dict, int]:
    body, ctype = encode_multipart(files)
    req = urllib.request.Request(f"{url}/reconstruct", data=body, headers={"Content-Type": ctype}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read())
    return resp, round((time.perf_counter() - t0) * 1000)


def run_person(person: Path, url: str, out: Path, flame, lms) -> dict:
    files = {k: v for k, v in find_inputs(person).items() if k != "video"}  # video şimdilik yok sayılır
    row: dict = {"person": person.name, "views": sorted(files), "yaw": {}, "px": {}, "warnings": [], "ok": False}
    missing = [v for v in ("front", "right45", "left45") if v not in files]
    if missing:
        row["reason"] = "eksik fotoğraf: " + ", ".join(missing)
        return row
    images = {v: _server_image(p) for v, p in files.items()}  # sunucuyla aynı çözücü + küçültme

    # 1) sunucu: kapı (süre, çökme, dokulu model)
    try:
        resp, wall = post_reconstruct(url, files)
    except Exception as e:  # noqa: BLE001
        row["reason"] = f"istek hatası: {e}"
        return row
    row.update(elapsed_ms=resp["elapsed_ms"], wall_ms=wall, steps_ms=resp["steps_ms"], warnings=resp["warnings"],
               model_id=resp["model_id"])
    glb = out / f"{person.name}.glb"
    with urllib.request.urlopen(url + resp["glb_url"], timeout=60) as r:
        glb.write_bytes(r.read())
    with urllib.request.urlopen(url + resp["nose_regions_url"], timeout=60) as r:
        regions = json.loads(r.read())
    bad = [w for w in resp["warnings"] if w.startswith(("STUB", "HATA"))]
    textured = len(glb.read_bytes()) > 200_000 and "texture" in resp["steps_ms"]
    row["tools"] = len(regions.get("tools", []))
    reasons = []
    if bad:
        reasons.append("; ".join(bad))
    if not textured:
        reasons.append("dokusuz/yer tutucu GLB")
    if wall >= GATE_MS:
        reasons.append(f"{wall} ms ≥ 10 s")
    if row["tools"] != 12:
        reasons.append(f"burun aracı {row['tools']}/12")
    row["ok"] = not reasons
    row["reason"] = "; ".join(reasons)

    # 2) aynı işlem hattı fonksiyonları süreç içinde: görünüm başına yaw + px hata + overlay
    dets = {}
    for v, img in images.items():
        d = None if img is None else lms.detect(img)
        if d is not None:
            dets[v] = d
            row["yaw"][v] = round(d.yaw, 1)
        else:
            row["yaw"][v] = None
    if "front" in dets:
        res = fit_mod.fit_detections(flame, dets, debug_dir=out / f"{person.name}_overlay", images=images)
        row["px"] = {v: round(e, 2) for v, e in res.px_error.items()}
        row["fit_yaw"] = {v: round(c.yaw_deg, 1) for v, c in res.cameras.items()}
        row["px_rel"] = {}  # yüz boyutuna göre (%), farklı çözünürlükleri karşılaştırmak için
        for v, e in res.px_error.items():
            p = dets[v].points105
            row["px_rel"][v] = round(100 * e / np.linalg.norm(p.max(0) - p.min(0)), 2)

    # 3) renderlar: üst fotoğraf, alt GLB (sağ90 … sol90)
    top = [label(photo_tile(images.get(v)), f"foto {v}") for v, _ in VIEWS]
    bot = [label(render_glb(glb, y), f"model {y:+d}") for _, y in VIEWS]
    sheet = np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0)
    cv2.imwrite(str(out / f"{person.name}_views.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    glb.unlink()  # gönüllü kafası diskte kalmasın (sunucu çıktısı outputs/ altında zaten var)
    return row


def write_report(rows: list[dict], out: Path) -> None:
    (out / "report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| kişi | görünümler | uyarılar | MediaPipe yaw → fit yaw (°) | fit px hata (px / % yüz) | toplam ms | sonuç |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        order = [v for v, _ in VIEWS if v in r["views"]]
        yaw = " ".join(f"{v}:{r['yaw'].get(v)}→{r.get('fit_yaw', {}).get(v, '—')}" for v in order)
        px = " ".join(f"{v}:{r['px'][v]}/{r['px_rel'][v]}%" for v in order if v in r.get("px", {}))
        warn = "; ".join(r["warnings"]) or "—"
        res = "OK" if r["ok"] else f"HATA: {r.get('reason')}"
        lines.append(f"| {r['person']} | {len(r['views'])} | {warn} | {yaw} | {px} | {r.get('wall_ms', '—')} "
                     f"({r.get('elapsed_ms', '—')} sunucu) | {res} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    flame = load_flame(ASSETS_DIR)
    lms = lm_mod.Landmarks(ASSETS_DIR, getattr(flame, "mp_landmark_indices", None))
    rows = []
    for person in sorted(p for p in args.inp.iterdir() if p.is_dir()):
        try:
            rows.append(run_person(person, args.url.rstrip("/"), args.out, flame, lms))
        except Exception as e:  # noqa: BLE001 — bir kişi düşerse diğerleri devam etsin
            rows.append({"person": person.name, "views": [], "yaw": {}, "px": {}, "warnings": [], "ok": False,
                         "reason": f"araç hatası: {type(e).__name__}: {e}"})
        print(f"[{person.name}] {'OK' if rows[-1]['ok'] else 'HATA'} {rows[-1].get('wall_ms')} ms {rows[-1].get('reason', '')}")
    write_report(rows, args.out)
    return 0 if all(r["ok"] for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
