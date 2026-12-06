"""12:30 gizli test çalıştırıcısı: klasör → kişi başına /reconstruct → GLB + JSON'lar + süre logu.

Sahibi: B

Kullanım (repo kökünden):
    python scripts/run_test_set.py <klasör> [--api http://localhost:8000] [--person AD] [--yes]
    python scripts/run_test_set.py --dry-run          # data/dev/pNN (p01, p02, …) ile kayıt provası

Klasör düzeni (ikisi de olur):
    <klasör>/<kişi>/<herhangi ad>.jpg        → her alt klasör bir kişi
    <klasör>/<kişi>_<görünüm>.jpg            → gevşek dosyalar ad önekine göre gruplanır
Dosya adları Türkçe/İngilizce, büyük/küçük harf fark etmez: ön/on/front, sağ/sag/right, sol/left,
profil/profile/90, çapraz/45; .jpg .jpeg .png .heic .heif; video .mp4 .mov.
Adı anlaşılmayan dosyalar (IMG_1234.jpg, WhatsApp Image …) MediaPipe yaw'ına göre atanır: en cepheden = ön,
yaw > 0 = sağ, < 0 = sol, taraftaki büyük |yaw| = 90°, küçüğü = 45°. Seçilen eşleme yazdırılır; araç ASLA
sormaz ve ad yüzünden hiçbir kişiyi atlamaz (--yes eski betiklerle uyumluluk için duruyor).

Sıra: Kişi 1 önce ve TEK BAŞINA (zorunlu: 10 dk içinde model yoksa takım 0 alır), sonra 2 ve 3.
Çıktı: <out>/<kişi>/head.glb, nose_regions.json, changes.json (değişiklik JSON'u, araçlar varsayılanda),
response.json, timing.json; <out>/timing.csv. Varsayılan <out> = outputs/testrun (git'e girmez).
API'ye ulaşılamazsa işlem hattı aynı süreçte (backend/app içe aktarılarak) çalıştırılır ve bu açıkça yazılır.
Bir kişinin hatası diğerlerini durdurmaz.
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import re
import sys
import time
import unicodedata
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("front", "right45", "left45")
OPTIONAL = ("right90", "left90", "video")
VIEWS = REQUIRED + OPTIONAL
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov"}
STEP_NAMES = ("check", "landmarks", "video", "fit", "nose", "texture", "export")  # contracts/api.md
VIEW_TR = {"front": "Ön", "right45": "Sağ 45°", "left45": "Sol 45°", "right90": "Sağ 90°", "left90": "Sol 90°", "video": "Video"}

FRONT_WORDS = {"on", "onden", "front", "frontal", "duz", "karsi"}
RIGHT_WORDS = {"sag", "right"}
LEFT_WORDS = {"sol", "left"}
PROFILE_WORDS = {"90", "profil", "profile"}
SIDE_WORD = "yan"  # Türkçe "yan" = profil → 90° (45/çapraz yazıyorsa 45)
DIAG_WORDS = {"45", "capraz", "diagonal", "oblique", "ceyrek"}
VIEW_WORDS = FRONT_WORDS | RIGHT_WORDS | LEFT_WORDS | PROFILE_WORDS | DIAG_WORDS | {"r", "l", "yan", "video", "vid"}
# Telefon/mesajlaşma dosya adlarındaki anlamsız sözcükler: kişi adı sayılmaz (IMG_1234, WhatsApp Image … at 12.31.04)
GENERIC_WORDS = {"img", "image", "images", "photo", "foto", "fotograf", "resim", "whatsapp", "dsc", "dscn", "pxl", "mvimg",
                 "screenshot", "at", "copy", "kopya", "jpeg", "jpg", "png", "heic", "heif", "mov", "mp4", "vid", "video"}
YAW_PROFILE_MIN = 40.0  # MediaPipe büyük açıyı küçük okur (45° ≈ 27–35°, profil ≈ 50–60°): bu değerden büyük → 90° adayı
YAW_45_TYPICAL = 35.0
_TR = str.maketrans({"ç": "c", "Ç": "c", "ğ": "g", "Ğ": "g", "ı": "i", "I": "i", "İ": "i", "ö": "o", "Ö": "o",
                     "ş": "s", "Ş": "s", "ü": "u", "Ü": "u"})


# ----------------------------------------------------------------------------- dosya adı → görünüm
def words(stem: str) -> list[str]:
    """Türkçe karakterleri katla, küçük harfe çevir, ayraçlarda ve harf/rakam sınırlarında böl."""
    s = unicodedata.normalize("NFC", stem).translate(_TR).lower()
    s = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", s)
    return [w for w in re.split(r"[^a-z0-9]+", s) if w]


def classify(path: Path) -> tuple[str | None, str]:
    """Dosya → (görünüm | None, not). Not boş değilse eşleme belirsizdir (onay istenir)."""
    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        return "video", ""
    if ext not in IMAGE_EXTS:
        return None, "desteklenmeyen uzantı"
    w = set(words(path.stem))
    yan = SIDE_WORD in w
    has_angle = bool(w & (PROFILE_WORDS | DIAG_WORDS)) or yan
    right = bool(w & RIGHT_WORDS) or ("r" in w and has_angle)
    left = bool(w & LEFT_WORDS) or ("l" in w and has_angle)
    if right and left:
        return None, "hem sağ hem sol geçiyor"
    if right or left:
        side = "right" if right else "left"
        if w & PROFILE_WORDS:
            return f"{side}90", ""
        if w & DIAG_WORDS:
            return f"{side}45", ""
        if yan:
            return f"{side}90", ""
        return f"{side}45", "açı yazmıyor, 45° varsayıldı"
    if w & FRONT_WORDS:
        return "front", ""
    if has_angle:
        return None, "açı var ama sağ/sol yok"
    return None, "görünüm adı tanınmadı"


def person_key(path: Path) -> str:
    """Gevşek dosyada kişi adı: görünüm kelimeleri çıkarıldıktan sonra kalan ad (yoksa '')."""
    rest = [w for w in words(path.stem) if w not in VIEW_WORDS]
    if all(w in GENERIC_WORDS or w.isdigit() for w in rest):  # IMG_1234, WhatsApp Image … → kişi adı yok
        return ""
    return "_".join(rest)


def natural(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name.lower())]


def discover_people(folder: Path) -> dict[str, list[Path]]:
    """Alt klasörler = kişiler; kökteki gevşek dosyalar ad önekine göre gruplanır. Sıra: doğal sıralama."""
    media = lambda p: p.is_file() and p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS  # noqa: E731
    people: dict[str, list[Path]] = {}
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = sorted(p for p in d.iterdir() if media(p))
        if files:
            people[d.name] = files
    for f in sorted(p for p in folder.iterdir() if media(p)):
        people.setdefault(person_key(f) or folder.name, []).append(f)
    return dict(sorted(people.items(), key=lambda kv: natural(kv[0])))


def map_views(files: list[Path]) -> tuple[dict[str, Path], list[str]]:
    """Dosyalar → {görünüm: dosya} ve sorun listesi (boşsa onaysız çalıştırılabilir)."""
    mapping: dict[str, Path] = {}
    problems: list[str] = []
    for f in files:
        view, note = classify(f)
        if view is None:
            problems.append(f"{f.name}: {note} → kullanılmayacak")
            continue
        if note:
            problems.append(f"{f.name}: {note}")
        if view in mapping:
            problems.append(f"{VIEW_TR[view]} için birden fazla dosya: {mapping[view].name}, {f.name} → ilki kullanılacak")
            continue
        mapping[view] = f
    for v in REQUIRED:
        if v not in mapping:
            problems.append(f"zorunlu görünüm eksik: {VIEW_TR[v]}")
    return mapping, problems


# ----------------------------------------------------------------------------- yaw ile görünüm ataması
IMG_VIEWS = ("front", "right45", "left45", "right90", "left90")
SIDES = (("right45", "right90"), ("left45", "left90"))


def assign_by_yaw(pool: list[Path], open_slots: list[str], yaw_of) -> tuple[dict[str, Path], list[str]]:
    """Adı anlaşılmayan fotoğrafları MediaPipe yaw'ına göre boş görünümlere dağıtır. ASLA kişiyi atlamaz.

    yaw_of(dosya) → derece (landmarks.py kuralı: yaw > 0 = kişinin SAĞ yanağı görünür) ya da None (yüz bulunamadı).
    Kurallar: en cepheden (|yaw| en küçük) = Ön; pozitif = sağ, negatif = sol; tarafta en büyük |yaw| ≥ 40° = 90°,
    diğeri 45°; zorunlu görünümler (ön, 45'ler) isteğe bağlı 90'lardan önce dolar; yüz bulunamayan (gerçek profil)
    dosyalar dosya sırasıyla kalan boşlara gider. Dönüş: (görünüm → dosya, açıklama satırları).
    """
    open_ = set(open_slots)
    out: dict[str, Path] = {}
    notes: list[str] = []
    yaws = {f: yaw_of(f) if yaw_of else None for f in pool}
    face = [f for f in pool if yaws[f] is not None]
    noface = [f for f in pool if yaws[f] is None]  # havuz doğal dosya sırasında
    if yaw_of is None and pool:
        notes.append("MediaPipe kullanılamadı → dosya sırası (ön, sağ 45°, sol 45°, …) varsayıldı")

    def take(view: str, f: Path, why: str) -> None:
        out[view] = f
        open_.discard(view)
        notes.append(f"{VIEW_TR[view]} ← {f.name} ({why})")

    def yaw_str(f: Path) -> str:
        return f"yaw {yaws[f]:+.0f}°"

    if "front" in open_ and face:
        f0 = min(face, key=lambda f: abs(yaws[f]))
        face.remove(f0)
        take("front", f0, f"en cepheden, {yaw_str(f0)}")

    right = sorted((f for f in face if yaws[f] >= 0), key=lambda f: -abs(yaws[f]))
    left = sorted((f for f in face if yaws[f] < 0), key=lambda f: -abs(yaws[f]))
    for need, have, other in (("right45", right, left), ("left45", left, right)):
        if need in open_ and not have and len(other) >= 2:  # bir taraf boş, diğeri iki fazla: işareti en belirsiz olan taşınır
            moved = min(other, key=lambda f: abs(yaws[f]))
            other.remove(moved)
            have.append(moved)
            notes.append(f"{moved.name}: {yaw_str(moved)} ama {VIEW_TR[need]} boş → o tarafa atandı")

    leftovers: list[Path] = []
    for (s45, s90), cand in zip(SIDES, (right, left)):
        cand = list(cand)
        if s90 in open_ and cand:
            big = [f for f in cand if abs(yaws[f]) >= YAW_PROFILE_MIN]
            if big and (len(cand) >= 2 or s45 not in open_):  # zorunlu 45 önce: tek dosya 45 olur
                f1 = max(big, key=lambda f: abs(yaws[f]))
                cand.remove(f1)
                take(s90, f1, f"profil, {yaw_str(f1)}")
        if s45 in open_ and cand:
            f2 = min(cand, key=lambda f: abs(abs(yaws[f]) - YAW_45_TYPICAL))
            cand.remove(f2)
            take(s45, f2, f"{yaw_str(f2)}")
        leftovers += cand

    # zorunlu görünümler hâlâ boşsa: artan fotoğraflar (|yaw| büyükten) ve yüz bulunamayanlar, dosya sırasıyla
    spare = sorted(leftovers, key=lambda f: -abs(yaws[f])) + noface
    for view in [v for v in ("front", "right45", "left45") if v in open_]:
        if spare:
            f = spare.pop(0)
            take(view, f, "yüz bulunamadı, dosya sırası" if yaws[f] is None else f"yedek, {yaw_str(f)}")
    # kalan 90'lar: yüz bulunamayan (gerçek profil) dosyalar sırayla
    for view in [v for v in ("right90", "left90") if v in open_]:
        nf = [f for f in spare if yaws[f] is None]
        if nf:
            spare.remove(nf[0])
            take(view, nf[0], "yüz bulunamadı (profil), dosya sırasından varsayıldı — sağ/sol doğrulanamadı")
    for f in spare:
        notes.append(f"{f.name}: kullanılmadı (fazla fotoğraf)")
    return out, notes


def resolve_views(files: list[Path], yaw_of=None) -> tuple[dict[str, Path], list[str]]:
    """Önce dosya adlarından (güvenli olanlar), sonra yaw ile: HER kişi için bir eşleme döndürür, asla atlamaz.

    Güvenli ad = tek anlamlı, notsuz, ve o görünüm için ilk dosya. Gerisi (IMG_1234, WhatsApp Image …, çelişkili
    adlar, çift dosya) havuza girer ve `assign_by_yaw` ile boş görünümlere dağıtılır.
    """
    mapping: dict[str, Path] = {}
    pool: list[Path] = []
    notes: list[str] = []
    for f in files:
        view, note = classify(f)
        if view == "video":
            mapping.setdefault("video", f)
        elif view in IMG_VIEWS and not note and view not in mapping:
            mapping[view] = f
        elif f.suffix.lower() in IMAGE_EXTS:
            pool.append(f)
    open_slots = [v for v in IMG_VIEWS if v not in mapping]
    if pool:
        if yaw_of is not None and callable(getattr(yaw_of, "prepare", None)):
            yaw_of.prepare()
        assigned, anotes = assign_by_yaw(pool, open_slots, yaw_of)
        mapping.update(assigned)
        notes += ["adı anlaşılmayan dosyalar yaw ile atandı:"] + [f"  {n}" for n in anotes]
    for v in REQUIRED:
        if v not in mapping:
            notes.append(f"UYARI: zorunlu görünüm eksik: {VIEW_TR[v]} (yeterli fotoğraf yok) — yine de denenecek")
    return mapping, notes


def pick_video_frames(cands: list[tuple], missing: list[str]) -> dict[str, int]:
    """Video kare adaylarından (yaw, yüz keskinliği, yüz genişliği px[, pitch]) eksik görünümlere kare seçer → {görünüm: aday sırası}.

    Elenir: keskinliği medyanın %60'ından düşük ya da yüz genişliği 80 px'ten küçük kareler. Ön = en cepheden;
    sağ/sol 45° = ±35°'ye en yakın (±20° içinde), yoksa o yöndeki en uç kare (en az 8°). Aynı kare iki kez kullanılmaz.
    pitch verilirse ön karede başı eğik (aşağı/yukarı bakan) kareler cezalandırılır: |yaw| + 0.7·|pitch|."""
    if not cands:
        return {}
    med = sorted(c[1] for c in cands)[len(cands) // 2]
    ok = [i for i, c in enumerate(cands) if c[1] >= 0.6 * med and c[2] >= 80] or list(range(len(cands)))
    out: dict[str, int] = {}
    if "front" in missing:
        pitch = lambda i: abs(cands[i][3]) if len(cands[i]) > 3 else 0.0  # noqa: E731
        out["front"] = min(ok, key=lambda i: (abs(cands[i][0]) + 0.7 * pitch(i), -cands[i][1]))
    for view, sign in (("right45", 1.0), ("left45", -1.0)):
        if view not in missing:
            continue
        pool = [i for i in ok if i not in out.values() and sign * cands[i][0] >= 8.0]
        if not pool:
            continue
        near = [i for i in pool if abs(cands[i][0] - sign * 35.0) <= 20.0]
        out[view] = (min(near, key=lambda i: (abs(cands[i][0] - sign * 35.0), -cands[i][1])) if near
                     else max(pool, key=lambda i: sign * cands[i][0]))
    return out


def fill_from_video(mapping: dict[str, Path], workdir: Path, yaw_of: "MediaPipeYaw") -> list[str]:
    """Fotoğrafı olmayan zorunlu görünümleri videodan çıkarılan karelerle doldurur (yalnızca eksik slotlar). Not listesi döner."""
    video = mapping.get("video")
    missing = [v for v in REQUIRED if v not in mapping]
    if video is None or not missing:
        return []
    import cv2
    import numpy as np

    yaw_of.prepare()
    if yaw_of.landmarker is None:
        return ["UYARI: video kareleri seçilemedi (MediaPipe açılamadı)"]
    sys.path.insert(0, str(ROOT / "backend"))
    from app import video_frames as VF
    from app.landmarks import _detect_raw, _euler_from_matrix

    frames, _ = VF.read_frames(video)
    step = max(1, len(frames) // 150)
    cands, imgs = [], []
    for _, rgb in frames[::step]:
        out = _detect_raw(yaw_of.landmarker, rgb)
        if out is None or out[1] is None:
            continue
        lm = out[0]
        yaw, pitch, _ = _euler_from_matrix(out[1])
        cands.append((float(yaw), float(VF._face_sharpness(rgb, lm[:, :2])), float(np.ptp(lm[:, 0])), float(pitch)))
        imgs.append(rgb)
    chosen = pick_video_frames(cands, missing)
    workdir.mkdir(parents=True, exist_ok=True)
    notes = []
    for view, i in chosen.items():
        path = workdir / f"{view}.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(imgs[i], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        mapping[view] = path
        notes.append(f"{VIEW_TR[view]} videodan alındı (yaw {cands[i][0]:+.0f}°, pitch {cands[i][3]:+.0f}°)")
    for v in missing:
        if v not in chosen:
            notes.append(f"UYARI: videoda {VIEW_TR[v]} için uygun kare bulunamadı")
    return notes


class MediaPipeYaw:
    """Baş yaw'ı (derece, landmarks.py kuralı) için tembel yükleyici: yalnızca adlar anlaşılmazsa MediaPipe açılır.
    Kullanılamazsa (mediapipe/model yok) None döner → dosya sırası."""

    def __init__(self) -> None:
        self.ready = False
        self.landmarker = None

    def prepare(self) -> None:
        if self.ready:
            return
        self.ready = True
        try:
            sys.path.insert(0, str(ROOT / "backend"))
            from app.landmarks import load_landmarker

            task = next(iter(sorted((ROOT / "backend" / "assets").rglob("face_landmarker.task"))), None)
            if task is None:
                raise FileNotFoundError("face_landmarker.task yok")
            self.landmarker = load_landmarker(task)
        except Exception as e:  # noqa: BLE001
            print(f"  ! MediaPipe açılamadı ({type(e).__name__}: {e}) → dosya sırası kullanılacak")

    @staticmethod
    def load_rgb(path: Path):
        import cv2
        import numpy as np

        data = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)  # EXIF yönünü uygular
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image, ImageOps

        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        with Image.open(path) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))

    def __call__(self, path: Path):
        self.prepare()
        if self.landmarker is None:
            return None
        try:
            from app.landmarks import _detect_raw, _euler_from_matrix

            out = _detect_raw(self.landmarker, self.load_rgb(path))
            if out is None or out[1] is None:
                return None
            return float(_euler_from_matrix(out[1])[0])
        except Exception:  # noqa: BLE001 — okunamayan/bozuk fotoğraf: yüz yok sayılır, kişi atlanmaz
            return None


# ----------------------------------------------------------------------------- API istemcileri
def encode_multipart(files: dict[str, Path]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for field, path in files.items():
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{path.name}"\r\n'
                     f"Content-Type: {ctype}\r\n\r\n".encode())
        parts.append(path.read_bytes())
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class HttpClient:
    mode = "API"

    def __init__(self, base: str) -> None:
        self.base = base

    def reconstruct(self, files: dict[str, Path]) -> dict:
        body, ctype = encode_multipart(files)
        req = urllib.request.Request(f"{self.base}/reconstruct", data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())

    def get(self, path: str) -> bytes:
        with urllib.request.urlopen(self.base + path, timeout=120) as r:
            return r.read()


class InProcessClient:
    """API'ye ulaşılamazsa: backend/app aynı süreçte, aynı uç noktalarla (FastAPI TestClient)."""

    mode = "SÜREÇ İÇİ (API'ye ulaşılamadı)"

    def __init__(self) -> None:
        sys.path.insert(0, str(ROOT / "backend"))
        from fastapi.testclient import TestClient

        from app.main import app

        t0 = time.perf_counter()
        self._cm = TestClient(app)
        self.client = self._cm.__enter__()  # lifespan: modeller bir kez yüklenir
        print(f"  modeller yüklendi ({time.perf_counter() - t0:.1f} sn, kişi sürelerine dahil değil)")

    def reconstruct(self, files: dict[str, Path]) -> dict:
        payload = {v: (p.name, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
                   for v, p in files.items()}
        r = self.client.post("/reconstruct", files=payload)
        r.raise_for_status()
        return r.json()

    def get(self, path: str) -> bytes:
        r = self.client.get(path)
        r.raise_for_status()
        return r.content

    def close(self) -> None:
        self._cm.__exit__(None, None, None)


def health(base: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=timeout) as r:
            return json.loads(r.read()).get("ok") is True
    except Exception:  # noqa: BLE001
        return False


def make_client(api: str):
    base = api.rstrip("/")
    u = urlparse(base)
    if u.hostname == "localhost":  # Windows'ta localhost önce IPv6 dener: istek başına ~2 sn kayıp
        fast = base.replace("localhost", "127.0.0.1", 1)
        if health(fast):
            print(f"API: {fast} (localhost yerine; Windows IPv6 gecikmesini önler)")
            return HttpClient(fast)
    if health(base):
        print(f"API: {base}")
        return HttpClient(base)
    print("!" * 78)
    print(f"!! API'YE ULAŞILAMADI ({base}) → işlem hattı BU SÜREÇTE çalıştırılıyor (backend/app)")
    print("!" * 78)
    return InProcessClient()


# ----------------------------------------------------------------------------- çıktılar
def changes_json(model_id: str, regions: dict) -> dict:
    """contracts/changes.schema.json: henüz düzenleme yok → araçlar varsayılan değerinde."""
    tools = {t["id"]: t["default"] for t in regions.get("tools", [])}
    units = {t["id"]: t["unit"] for t in regions.get("tools", [])}
    return {"model_id": model_id, "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "tools": tools, "units": units, "history": []}


def warnings_tr(warnings: list[str]) -> list[str]:
    out: list[str] = []
    profiles = sorted({w.split(":", 1)[0] for w in warnings
                       if w.split(":", 1)[0] in ("right90", "left90") and "bulunamad" in w.lower()})
    if profiles:  # MediaPipe profilde yüz bulamaz; ±90 yalnızca siluet içindir → hata değil
        out.append(f"Bilgi: {', '.join(VIEW_TR[p] for p in profiles)} profilde yüz noktası yok (beklenen; siluet için kullanılır)")
    for w in warnings:
        if w.split(":", 1)[0] in profiles and "bulunamad" in w.lower():
            continue
        if w in out:
            continue
        if w.startswith("STUB:"):
            out.append("Atlandı: " + w[5:].strip())
        elif w.startswith("HATA:"):
            out.append("Hata: " + w[5:].strip())
        else:
            out.append(w)
    if any("çevir" in w.lower() or "yanağınız" in w.lower() for w in warnings):
        out.append("Not: sağ/sol fotoğraflar ters adlandırılmış olabilir; backend MediaPipe yönüyle düzeltir.")
    return out


def run_person(client, name: str, files: dict[str, Path], out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    start = datetime.now()
    print(f"\n[{start:%H:%M:%S}] BAŞLADI  {name}  ← " + ", ".join(f"{VIEW_TR[v]}={p.name}" for v, p in files.items()), flush=True)
    t0 = time.perf_counter()
    resp = client.reconstruct(files)
    (out / "head.glb").write_bytes(client.get(resp["glb_url"]))
    regions_raw = client.get(resp["nose_regions_url"])
    (out / "nose_regions.json").write_bytes(regions_raw)
    wall = time.perf_counter() - t0
    end = datetime.now()
    regions = json.loads(regions_raw)
    (out / "changes.json").write_text(json.dumps(changes_json(resp["model_id"], regions), ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "response.json").write_text(json.dumps(resp, ensure_ascii=False, indent=2), encoding="utf-8")
    timing = {"person": name, "start": start.isoformat(timespec="seconds"), "end": end.isoformat(timespec="seconds"),
              "wall_s": round(wall, 2), "server_ms": resp.get("elapsed_ms"), "steps_ms": resp.get("steps_ms", {}),
              "mode": client.mode, "tools": len(regions.get("tools", []))}
    (out / "timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{end:%H:%M:%S}] BİTTİ    {name}", flush=True)
    return {**timing, "model_id": resp.get("model_id"), "warnings": resp.get("warnings", [])}


def banner(idx: int, total: int, name: str, ok: bool, secs: float | None, notes: list[str]) -> None:
    status = "BAŞARILI" if ok else "BAŞARISIZ"
    t = f"{secs:.1f} sn".replace(".", ",") if secs is not None else "—"
    print("=" * 78)
    print(f"  KİŞİ {idx}/{total}  ·  {name}  ·  {t}  ·  {status}")
    for n in notes or (["uyarı yok"] if ok else []):
        print(f"    - {n}")
    print("=" * 78, flush=True)


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, help="test klasörü (kişi alt klasörleri ya da gevşek dosyalar)")
    ap.add_argument("--in", dest="folder_opt", type=Path, help=argparse.SUPPRESS)  # eski ad (smoke_e2e)
    ap.add_argument("--api", "--url", dest="api", default="http://localhost:8000", help="backend taban URL'si")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "testrun", help="çıktı klasörü")
    ap.add_argument("--person", help="yalnızca bu kişiyi çalıştır")
    ap.add_argument("--dry-run", action="store_true", help="data/dev/pNN klasörleriyle (p01, p02, …) kayıt provası")
    ap.add_argument("--yes", "-y", action="store_true", help="eskiden belirsiz eşlemede sorardı; artık hiç sormaz (uyumluluk için duruyor)")
    args = ap.parse_args(argv)

    folder = args.folder or args.folder_opt or (ROOT / "data" / "dev" if args.dry_run else None)
    if folder is None or not folder.is_dir():
        print(f"Klasör bulunamadı: {folder}", file=sys.stderr)
        return 1
    people = discover_people(folder)
    if args.dry_run:
        rehearsal = {k: v for k, v in people.items() if re.fullmatch(r"p\d+", k.lower())}
        people = rehearsal or people
    if args.person:
        people = {k: v for k, v in people.items() if k == args.person}
    if not people:
        hint = " — prova için önce data/dev/p01, p02, … klasörlerine fotoğrafları koyun" if args.dry_run else ""
        print(f"Kişi bulunamadı: {folder}" + (f" (--person {args.person})" if args.person else "") + hint, file=sys.stderr)
        return 1

    print(f"Test klasörü: {folder} · {len(people)} kişi: {', '.join(people)} · çıktı: {args.out}")
    plans: list[tuple[str, dict[str, Path] | None]] = []
    yaw_of = MediaPipeYaw()
    for name, files in people.items():
        mapping, notes = resolve_views(files, yaw_of)  # asla sormaz, asla atlamaz (--yes artık yalnızca uyumluluk için)
        notes += fill_from_video(mapping, args.out / name / "_video_frames", yaw_of)  # yalnızca video varsa ve fotoğraf eksikse
        notes = [n for n in notes if not (n.startswith("UYARI: zorunlu görünüm eksik") and any(f": {VIEW_TR[v]} (" in n for v in mapping))]
        print(f"\n{name}:")
        for v in VIEWS:
            print(f"  {VIEW_TR[v]:8} ← {mapping[v].name if v in mapping else '—'}")
        for n in notes:
            print(f"  ! {n}")
        plans.append((name, mapping))

    client = make_client(args.api)
    rows = []
    total = len(plans)
    try:
        for idx, (name, mapping) in enumerate(plans, 1):
            if idx == 2:
                print("\n— Kişi 1 bitti. Sırada Kişi 2 ve 3. —")
            if mapping is None:
                banner(idx, total, name, False, None, ["eşleme onaylanmadı, atlandı"])
                rows.append({"person": name, "status": "skipped"})
                continue
            t0 = time.perf_counter()
            try:
                res = run_person(client, name, mapping, args.out / name)
            except Exception as e:  # bir kişi düşerse diğerleri devam etsin
                secs = time.perf_counter() - t0
                banner(idx, total, name, False, secs, [f"Hata: {type(e).__name__}: {e}"])
                rows.append({"person": name, "status": f"error:{type(e).__name__}: {e}", "wall_s": round(secs, 2)})
                continue
            notes = warnings_tr(res["warnings"])
            if res["tools"] != 12:
                notes.append(f"burun aracı sayısı {res['tools']} (12 bekleniyordu)")
            banner(idx, total, name, True, res["wall_s"], notes)
            steps = res.get("steps_ms", {})
            rows.append({"person": name, "status": "ok", "model_id": res["model_id"], "start": res["start"], "end": res["end"],
                         "wall_s": res["wall_s"], "elapsed_ms": res["server_ms"], "mode": res["mode"],
                         **{f"{s}_ms": steps.get(s) for s in STEP_NAMES}})
    finally:
        if isinstance(client, InProcessClient):
            client.close()

    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["person", "status", "model_id", "start", "end", "wall_s", "elapsed_ms", "mode"] + [f"{s}_ms" for s in STEP_NAMES]
    with open(args.out / "timing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\nÖZET: {ok}/{len(rows)} kişi başarılı · timing.csv → {args.out / 'timing.csv'}")
    return 0 if ok == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
