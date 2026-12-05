"""Face Research Lab London Set → kişi klasörleri (standart adlar), yalnızca test verisi.

Sahibi: A. Kaynak: DeBruine & Jones (2017), figshare doi:10.6084/m9.figshare.5047666 (data/ altında, gitignore;
ürüne girmez, commit edilmez). Yalnızca nötr setler. Yön denetimi (MediaPipe yaw): left_3quarter ≈ −34°,
right_3quarter ≈ +31° → veri setinin adları bizim kuralla aynı (right = kişinin sağ yanağı kameraya bakar).

Kullanım (backend/ içinden):
    ../venv/Scripts/python tools/london_prepare.py --src ../data/5047666 --n 20     # zip → data/london/raw → 20 kişi
"""

from __future__ import annotations

import argparse
import csv
import shutil
import zipfile
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
DST = BACKEND.parent / "data" / "london"
SETS = {"neutral_front": "front", "neutral_left_3quarter": "left45", "neutral_right_3quarter": "right45",
        "neutral_left_profile": "left90", "neutral_right_profile": "right90"}


def extract(src: Path) -> None:
    for z in SETS:
        with zipfile.ZipFile(src / f"{z}.zip") as zf:
            for i in zf.infolist():
                if i.filename.lower().endswith(".jpg") and not i.filename.startswith("__MACOSX"):
                    out = DST / "raw" / z / Path(i.filename).name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if not out.exists():
                        out.write_bytes(zf.read(i))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="5047666 klasörü (zip'ler + london_faces_info.csv)")
    ap.add_argument("--n", type=int, default=20, help="kimlik sırasına göre eşit aralıklı kişi sayısı (0 = hepsi)")
    a = ap.parse_args()
    extract(a.src)
    ids = sorted({p.name.split("_")[0] for p in (DST / "raw" / "neutral_front").glob("*.jpg")})
    ids = [i for i in ids if all(any((DST / "raw" / z).glob(f"{i}_*.jpg")) for z in SETS)]
    pick = ids if a.n <= 0 or a.n >= len(ids) else [ids[k] for k in np.linspace(0, len(ids) - 1, a.n).round().astype(int)]
    info = {r["face_id"]: r for r in csv.DictReader(open(a.src / "london_faces_info.csv", encoding="utf-8"))}
    for i in pick:
        out = DST / i
        out.mkdir(parents=True, exist_ok=True)
        for z, view in SETS.items():
            shutil.copyfile(next((DST / "raw" / z).glob(f"{i}_*.jpg")), out / f"{view}.jpg")
        r = info.get(i, {})
        print(f"{i}: {r.get('face_age', '?')} yaş, {r.get('face_gender', '?')}, {r.get('face_eth', '?')}")
    print(f"{len(pick)}/{len(ids)} kişi → {DST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
