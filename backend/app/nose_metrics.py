"""Burun ölçümleri: ölçeksiz oranlar ve açılar; 3D mesh'ten ve 2D fotoğraf landmark'larından AYNI tanımla.

"Hedefe benzet" (target.py) bunları kullanır. Ölçümler yalnızca geometridir; "referans aralığı" (aesthetic_references.json)
dışında hiçbir değerlendirme içermez.

Ortak tanım: her ölçüm, adlandırılmış noktaların 2B koordinatlarından hesaplanır.
  profil düzlemi : 3D'de orta düzleme ortografik izdüşüm (z, y);  fotoğrafta profil (|yaw| ≥ 60°) görüntüsünün (x, y)'si
  ön düzlem      : 3D'de (x, y);                                   fotoğrafta ön (|yaw| ≤ 12°) görüntüsünün (x, y)'si
Açılar ve oranlar ölçek, düzlem içi dönme (baş eğimi) ve aynalamaya karşı değişmezdir; bu yüzden fotoğraf ile mesh
aynı formülü kullanır. Görüntü y'si aşağı, mesh y'si yukarıdır: işaretli büyüklükler (kemer) yön için bir iç noktaya
(subnasale) göre tanımlanır, eksen yönüne bağlı değildir.

Ölçümler (id · düzlem · tanım; profil ölçümleri sagital düzlemde, yani orta hatta izdüşümle):
  nasofrontal_angle  profil  glabella–nasion doğrusu ile nasion→rhinion (burun sırtı teğeti) arasındaki açı (derece)
  nasolabial_angle   profil  kolumella teğeti (subnasale→kolumella) ile subnasale→labrale superius arasındaki açı (derece)
  goode_ratio        profil  Goode: projeksiyon / uzunluk. Projeksiyon = pronasale'nin nasion–alar kıvrım doğrusuna
                             dik uzaklığı (alar kıvrımdan ucun yatay çıkıklığı; Öklid mesafesi değil),
                             uzunluk = |nasion→pronasale|
  hump_ratio         profil  sırt noktalarının nasion–pronasale doğrusundan en büyük (öne +) sapması / |nasion→pronasale|
  length_ratio       profil  |nasion→pronasale| / |nasion→menton|
  alar_intercanthal  ön      kanat genişliği (alare_l↔alare_r) / iç göz köşeleri arası
  tip_alar_ratio     ön      uç genişliği (tip_l↔tip_r) / kanat genişliği
  deviation_ratio    ön      pronasale'nin glabella–menton orta hattından yanal uzaklığı / kanat genişliği

Her ölçüm {value, reliable, source, reason} döner; güvenilmez ölçüm hedefe katılmaz ve değeri uydurulmaz (None).

3D yumuşak doku nasion'u ve profil glabellası araç anchor'ından ALINMAZ, profil eğrisinden dinamik bulunur
(mesh_points): nasion = rhinion ile alın arasındaki en derin (en içbükey) nokta; glabella = nasion'un 5–30 mm
yukarısında alın profilinin en öndeki noktası. Bu bantta nasion'dan önde nokta yoksa nazofrontal açı güvenilmez.
Mesh takım koordinatlarında olmalı (Y yukarı, Z öne). Kural ve doğrulama: docs/target_match.md.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ANCHORS_PATH = Path(__file__).with_name("nose_anchors.json")

PROFILE_METRICS = ("nasofrontal_angle", "nasolabial_angle", "goode_ratio", "hump_ratio", "length_ratio")
FRONT_METRICS = ("alar_intercanthal", "tip_alar_ratio", "deviation_ratio")
ALL_METRICS = PROFILE_METRICS + FRONT_METRICS

METRIC_INFO: dict[str, dict] = {
    "nasofrontal_angle": {"label": "Burun kökü açısı (nazofrontal)", "unit": "deg", "plane": "profile"},
    "nasolabial_angle": {"label": "Burun–dudak açısı (nazolabial)", "unit": "deg", "plane": "profile"},
    "goode_ratio": {"label": "Uç çıkıklığı oranı (Goode)", "unit": "ratio", "plane": "profile"},
    "hump_ratio": {"label": "Sırt kemeri oranı", "unit": "ratio", "plane": "profile"},
    "length_ratio": {"label": "Burun uzunluğu / yüz yüksekliği", "unit": "ratio", "plane": "profile"},
    "alar_intercanthal": {"label": "Kanat genişliği / göz içi mesafesi", "unit": "ratio", "plane": "front"},
    "tip_alar_ratio": {"label": "Uç genişliği / kanat genişliği", "unit": "ratio", "plane": "front"},
    "deviation_ratio": {"label": "Uç sapması / kanat genişliği", "unit": "ratio", "plane": "front"},
}

# Poz eşikleri (derece, landmarks.py euler kuralı)
PROFILE_MIN_YAW = 60.0
FRONT_MAX_YAW = 12.0

# MediaPipe Face Landmarker (478) indeksleri. Her biri fotoğraf üstüne çizilerek doğrulandı
# (backend/tools/target_debug.py → data/debug_target/*.png); doğrulama notu docs/target_match.md'de.
# "_near" çiftleri: (kişinin sağı, kişinin solu); profilde kameraya yakın taraf yaw işaretiyle seçilir.
MP_POINTS: dict[str, int | tuple[int, int]] = {
    "glabella": 9,
    "nasion": 168,
    "rhinion": 197,
    "pronasale": 4,
    "columella": 2,
    "subnasale": 164,
    "labrale_superius": 0,
    "menton": 152,
    "endocanthion": (133, 362),
    "alare": (129, 358),
    "alar_crease": (64, 294),
    "tip": (45, 275),
}
MP_DORSUM = (168, 6, 197, 195, 5, 4)  # nasion → pronasale orta hat


@dataclass
class Metric:
    value: float | None
    reliable: bool
    source: str  # "mesh" | "photo:profile" | "photo:front"
    reason: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


FACE_ANCHOR_NAMES = ("glabella", "labrale_superius", "menton", "endocanthion_l", "endocanthion_r")
NASION_WINDOW_M = 0.050  # nasion aranan profil penceresi: rhinion'un 0–50 mm yukarısı
GLABELLA_BAND_M = (0.005, 0.030)  # glabella: dinamik nasion'un 5–30 mm yukarısı
NASOFRONTAL_UNRELIABLE_TR = ("Burun kökü açısı bu modelde güvenilir ölçülemedi: alın profilinde burun kökünden önde "
                             "bir nokta yok.")
NOT_READY_TR = "Bu model için yüz referans noktaları henüz tanımlı değil; hedefe benzetme taslak aşamasında."


@lru_cache(maxsize=1)
def load_anchors() -> dict:
    return json.loads(ANCHORS_PATH.read_text(encoding="utf-8"))


def face_anchors_ready() -> bool:
    """face_anchors (FLAME vertex'leri) görsel olarak doğrulanıp nose_anchors.json'a yazıldı mı?"""
    fa = load_anchors().get("face_anchors") or {}
    return all(isinstance(fa.get(k), int) for k in FACE_ANCHOR_NAMES)


# --------------------------------------------------------------------------- ortak geometri (2B)
def _angle(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float:
    u, v = a - vertex, b - vertex
    c = float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _signed_line_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    return float((d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / max(np.linalg.norm(d), 1e-12))


def profile_metrics(P: dict[str, np.ndarray], dorsum: np.ndarray) -> dict[str, float]:
    """P: profil düzleminde 2B noktalar (glabella, nasion, rhinion, pronasale, columella, subnasale,
    labrale_superius, menton, alar_crease). dorsum: (k, 2) nasion→pronasale sırt noktaları."""
    n, prn = P["nasion"], P["pronasale"]
    length = _dist(n, prn)
    # Kemer: doğrunun subnasale'ye göre karşı tarafı = öne (+). Sırt noktaları uç noktaları hariç.
    inner = np.sign(_signed_line_distance(P["subnasale"], n, prn)) or 1.0
    dev = [-inner * _signed_line_distance(q, n, prn) for q in dorsum]
    return {
        "nasofrontal_angle": _angle(P["glabella"], n, P["rhinion"]),
        "nasolabial_angle": _angle(P["columella"], P["subnasale"], P["labrale_superius"]),
        "goode_ratio": abs(_signed_line_distance(prn, n, P["alar_crease"])) / length,
        "hump_ratio": (max(dev) if dev else 0.0) / length,
        "length_ratio": length / _dist(n, P["menton"]),
    }


def front_metrics(P: dict[str, np.ndarray]) -> dict[str, float]:
    """P: ön düzlemde 2B noktalar (alare_l/r, tip_l/r, endocanthion_l/r, pronasale, glabella, menton)."""
    alar = _dist(P["alare_l"], P["alare_r"])
    return {
        "alar_intercanthal": alar / _dist(P["endocanthion_l"], P["endocanthion_r"]),
        "tip_alar_ratio": _dist(P["tip_l"], P["tip_r"]) / alar,
        "deviation_ratio": abs(_signed_line_distance(P["pronasale"], P["glabella"], P["menton"])) / alar,
    }


# --------------------------------------------------------------------------- 3D mesh
def soft_tissue_nasion(V: np.ndarray, profile: list[int], rhinion: int) -> int | None:
    """Profil eğrisinde rhinion ile alın arasındaki EN DERİN nokta: rhinion'dan pencerenin tepesine çekilen kirişin
    en gerisinde (−z yönünde) kalan vertex. Eğri içbükey değilse (kirişin gerisinde nokta yoksa) None."""
    ry = V[rhinion, 1]
    win = [i for i in profile if ry < V[i, 1] <= ry + NASION_WINDOW_M]
    if len(win) < 3:
        return None
    top = max(win, key=lambda i: V[i, 1])
    a, b = V[rhinion][[2, 1]], V[top][[2, 1]]
    # kirişin hangi tarafı "geri": rhinion→tepe yukarı giderken −z tarafı. İşaretli uzaklık > 0 = geride.
    sign = -np.sign(_signed_line_distance(a + np.array([-1.0, 0.0]), a, b)) or 1.0
    depth = {i: -sign * _signed_line_distance(V[i][[2, 1]], a, b) for i in win if i != top}
    best = max(depth, key=depth.get)
    return best if depth[best] > 1e-6 else None


def profile_glabella(V: np.ndarray, profile: list[int], nasion: int) -> int | None:
    """Dinamik nasion'un 5–30 mm yukarısındaki bantta alın profilinin en öndeki (max z) vertex'i."""
    lo, hi = GLABELLA_BAND_M
    band = [i for i in profile if lo <= V[i, 1] - V[nasion, 1] <= hi]
    return max(band, key=lambda i: V[i, 2]) if band else None


def mesh_points(V: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, str]]:
    """FLAME mesh'ten adlandırılmış 3B noktalar + sırt noktaları + güvenilmezlik nedenleri {ölçüm: neden}.

    nose_anchors.json: anchors (burun), face_anchors (yüz), profile_midline (sagital profil vertex'leri, topoloji).
    Profil düzlemi noktaları "nasion" ve "glabella_profile" dinamiktir; "glabella" (face_anchors) ön düzlemde
    orta hat için kullanılır."""
    doc = load_anchors()
    A, F = doc["anchors"], doc.get("face_anchors") or {}
    missing = [k for k in FACE_ANCHOR_NAMES if k not in F]
    if missing:
        raise KeyError(f"nose_anchors.json face_anchors eksik: {missing}")
    pts = {name: V[i] for name, i in {**A, **F}.items()}
    pts["alar_crease"] = (V[A["alar_crease_l"]] + V[A["alar_crease_r"]]) / 2
    profile = doc.get("profile_midline") or doc["midline"]
    unreliable: dict[str, str] = {}
    n = soft_tissue_nasion(V, profile, A["rhinion"])
    if n is None:  # içbükeylik yok: nasion bulunamadı → nasion'a bağlı açı güvenilmez, uzunluklar anchor'la
        n = A["nasion"]
        unreliable["nasofrontal_angle"] = NASOFRONTAL_UNRELIABLE_TR
    g = profile_glabella(V, profile, n)
    if g is None or V[g, 2] <= V[n, 2]:
        unreliable["nasofrontal_angle"] = NASOFRONTAL_UNRELIABLE_TR
    pts["nasion"] = V[n]
    pts["glabella_profile"] = V[g] if g is not None else V[F["glabella"]]
    top, tip = V[n, 1], V[A["pronasale"], 1]
    mid = [i for i in doc["midline"] if tip < V[i, 1] < top]
    dorsum = V[sorted(mid, key=lambda i: -V[i, 1])] if mid else np.zeros((0, 3))
    return pts, dorsum, unreliable


def from_mesh(V: np.ndarray) -> dict[str, Metric]:
    V = np.asarray(V, dtype=np.float64)
    pts, dorsum, unreliable = mesh_points(V)
    prof = {k: v[[2, 1]] for k, v in pts.items()}  # sagital düzleme ortografik izdüşüm (z, y)
    prof["glabella"] = prof["glabella_profile"]
    front = {k: v[[0, 1]] for k, v in pts.items()}
    values = {**profile_metrics(prof, dorsum[:, [2, 1]]), **front_metrics(front)}
    return {k: Metric(float(values[k]), k not in unreliable, "mesh", unreliable.get(k, "")) for k in ALL_METRICS}


def mesh_values(V: np.ndarray) -> np.ndarray:
    """Çözücü için hızlı yol: ALL_METRICS sırasıyla değer vektörü."""
    m = from_mesh(V)
    return np.array([m[k].value for k in ALL_METRICS], dtype=np.float64)


# --------------------------------------------------------------------------- 2D fotoğraf
def _photo_points(points478: np.ndarray, near: int) -> dict[str, np.ndarray]:
    """near: 0 = kişinin sağı, 1 = solu (profilde kameraya yakın taraf). Çiftler hem _l/_r hem yakın taraf olarak döner."""
    P: dict[str, np.ndarray] = {}
    for name, idx in MP_POINTS.items():
        if isinstance(idx, tuple):
            P[f"{name}_r"], P[f"{name}_l"] = points478[idx[0]], points478[idx[1]]
            P[name] = points478[idx[near]]
        else:
            P[name] = points478[idx]
    return P


def from_detection(points478: np.ndarray, yaw: float, view: str) -> dict[str, Metric]:
    """Fotoğraf landmark'larından ölçümler. view: "profile" | "front". Poz uygun değilse ilgili ölçümler
    güvenilmez (value None) döner; hata fırlatmaz."""
    pts = np.asarray(points478, dtype=np.float64)[:, :2]
    out: dict[str, Metric] = {}
    if view == "profile":
        ok = abs(yaw) >= PROFILE_MIN_YAW
        reason = "" if ok else f"profil fotoğrafı değil (baş dönüşü {abs(yaw):.0f}°, en az {PROFILE_MIN_YAW:.0f}° gerekir)"
        # yaw > 0 → kişinin SAĞ yanağı görünür (landmarks.py kuralı) → yakın taraf = sağ (0)
        P = _photo_points(pts, 0 if yaw > 0 else 1)
        vals = profile_metrics(P, pts[list(MP_DORSUM[1:-1])]) if ok else {}
        for k in PROFILE_METRICS:
            out[k] = Metric(vals.get(k), ok, "photo:profile", reason)
    elif view == "front":
        ok = abs(yaw) <= FRONT_MAX_YAW
        reason = "" if ok else f"ön fotoğraf değil (baş dönüşü {abs(yaw):.0f}°, en fazla {FRONT_MAX_YAW:.0f}° olmalı)"
        vals = front_metrics(_photo_points(pts, 0)) if ok else {}
        for k in FRONT_METRICS:
            out[k] = Metric(vals.get(k), ok, "photo:front", reason)
    else:
        raise ValueError(view)
    return out
