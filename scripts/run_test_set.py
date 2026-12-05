"""Test seti çalıştırıcı: klasör → her kişi için /reconstruct → GLB + JSON + timing.csv.

Sahibi: B

Kullanım:
    python scripts/run_test_set.py --in data/holdout --out outputs/test_run --url http://127.0.0.1:8000

Girdi düzeni (plan §14): <in>/<kişi>/front.jpg, right45.jpg, left45.jpg [+ right90.jpg, left90.jpg, video.mp4]
Çıktı: <out>/<kişi>/head.glb, nose_regions.json, response.json ve <out>/timing.csv
Yalnızca standart kütüphane kullanır.
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import sys
import time
import uuid
import urllib.request
from pathlib import Path

REQUIRED = ("front", "right45", "left45")
OPTIONAL = ("right90", "left90", "video")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif", ".JPG", ".JPEG", ".PNG", ".HEIC")
VIDEO_EXTS = (".mp4", ".mov")
STEP_NAMES = ("check", "landmarks", "fit", "nose", "texture", "export")


def find_inputs(person_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for field in REQUIRED + OPTIONAL:
        exts = VIDEO_EXTS if field == "video" else IMAGE_EXTS
        for ext in exts:
            p = person_dir / f"{field}{ext}"
            if p.exists():
                files[field] = p
                break
    return files


def encode_multipart(files: dict[str, Path]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for field, path in files.items():
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{path.name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n".encode()
        )
        parts.append(path.read_bytes())
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def reconstruct(url: str, files: dict[str, Path]) -> dict:
    body, ctype = encode_multipart(files)
    req = urllib.request.Request(f"{url}/reconstruct", data=body, headers={"Content-Type": ctype}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as r:
        dest.write_bytes(r.read())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, type=Path, help="kişi klasörlerini içeren klasör")
    ap.add_argument("--out", required=True, type=Path, help="çıktı klasörü")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="backend taban URL'si (Windows'ta localhost IPv6 yüzünden yavaş)")
    args = ap.parse_args()
    url = args.url.rstrip("/")

    people = sorted(p for p in args.inp.iterdir() if p.is_dir())
    if not people:
        print(f"Kişi klasörü bulunamadı: {args.inp}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for person in people:
        files = find_inputs(person)
        missing = [f for f in REQUIRED if f not in files]
        if missing:
            print(f"[{person.name}] ATLANDI — eksik: {', '.join(missing)}")
            rows.append({"person": person.name, "status": "missing:" + "|".join(missing)})
            continue

        t0 = time.perf_counter()
        try:
            resp = reconstruct(url, files)
            out_dir = args.out / person.name
            out_dir.mkdir(parents=True, exist_ok=True)
            download(url + resp["glb_url"], out_dir / "head.glb")
            download(url + resp["nose_regions_url"], out_dir / "nose_regions.json")
            (out_dir / "response.json").write_text(json.dumps(resp, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:  # bir kişi düşerse diğerleri devam etsin
            print(f"[{person.name}] HATA: {e}")
            rows.append({"person": person.name, "status": f"error:{e}"})
            continue
        wall_ms = round((time.perf_counter() - t0) * 1000)

        steps = resp.get("steps_ms", {})
        row = {"person": person.name, "status": "ok", "model_id": resp.get("model_id"),
               "elapsed_ms": resp.get("elapsed_ms"), "wall_ms": wall_ms}
        row.update({f"{s}_ms": steps.get(s) for s in STEP_NAMES})
        rows.append(row)
        print(f"[{person.name}] ok — sunucu {resp.get('elapsed_ms')} ms, toplam {wall_ms} ms")

    fields = ["person", "status", "model_id", "elapsed_ms", "wall_ms"] + [f"{s}_ms" for s in STEP_NAMES]
    with open(args.out / "timing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"timing.csv → {args.out / 'timing.csv'}")
    return 0 if all(r["status"] == "ok" for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
