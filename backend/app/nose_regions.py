"""Burun bölgeleri: araç başına vertex + ağırlık + yön (contracts/nose_regions.schema.json).

Sahibi: C + A (uygulama: A)

Anchor'lar ortalama FLAME kafasında bir kez seçilir (backend/tools/pick_nose_anchors.py → nose_anchors.json);
bölgeler her kişinin FIT EDİLMİŞ mesh'inde hesaplanır (anchor'lar kişiyle birlikte hareket eder).

Ağırlık: w = peak · (1 − (d/r)²)² (d < r), d = merkeze 3B anizotropik (elipsoit) uzaklık; yalnızca yüzey
üzerinden (kenar grafiğinde Dijkstra) 2r içinde erişilebilen vertex'ler (göz küresi gibi ayrık parçalar ve
yüzeyde uzak kalanlar dışarıda). r, kişinin nasion–pronasale uzunluğuyla ölçeklenir. ARALIKLAR (yarışma raporundaki
değerler yalnızca öneri): ortalama kafa + fit edilmiş kafalarda uç değerlerde kenar uzunluğu değişimi < %30, ters
üçgen ve yeni öz-kesişim yok, görüntüsü doğal burun olan en geniş aralık; yarıçaplar buna göre büyütüldü
(tools/nose_range_sweep.py ile ölçülür). tip_rotation: lever (uzak kol ağırlığı ρ_uç/ρ ile kısılır) ve pivot altı
sönüm (üst dudak dönmez) ile ±25°. Bölgeler burun
maskesinin ≤ 10 mm çevresinde kalır → UV dikiş kopyası içermez (test ile doğrulanır); yine de frontend
dikiş kopyalarına (head_seams duplicate_of) kaynak vertex'in yer değiştirmesini kopyalamalıdır.

DEFORMASYON (frontend bunu birebir uygular; referans: `apply_tools`). base = fit edilmiş mesh (metre),
final = base + Σ_araç d_araç (her araç base üzerinden hesaplanır → sıra bağımsız, undo/reset kolay):
  unit "mm", type "axis"     : d_i = value · 1e-3 · w_i · axis
  unit "mm", type "radial_x" : d_i = value · 1e-3 · w_i · (sign(x_i), 0, 0)
        Genişlik araçlarında tepe ağırlığı 0.5'tir: her yan value/2 hareket eder → TOPLAM genişlik value mm
        değişir (kumpasla ölçülen büyüklük). Orta hatta w ∝ |x| → 0: sign(x)·w orta hattan sürekli geçer.
  unit "deg", type "rotate"  : vertex, pivot = base[direction.pivot_vertex] (= subnasale) etrafında,
        direction.axis ekseninde (sağ el kuralı) value · w_i derece döner. axis = (−1,0,0) → + değer uç YUKARI.
  unit "%",   type "axis"    : d_i = value / 100 · direction.offsets_m[i] · w_i · axis
        (sapma: offsets_m = orta hat eğrisini X = 0'a getiren x kayması; 100 % = tam düzeltme)
Ek alanlar (şema `direction` için ek alanlara izin verir): pivot_vertex (rotate), offsets_m (sapma).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

# 6 temel araç (plan §8.1)
CORE_TOOL_IDS = ("dorsal_hump", "tip_projection", "tip_rotation", "tip_width", "alar_base_width", "dorsal_width")
# 6 ek araç (plan §8.2)
EXTRA_TOOL_IDS = ("radix", "nose_length", "columella", "alar_flare", "deviation", "supratip")

ANCHORS_PATH = Path(__file__).with_name("nose_anchors.json")
MM = 1e-3
W_MIN = 1e-4


@dataclass(frozen=True)
class ToolSpec:
    id: str
    label_tr: str
    unit: str
    min: float
    max: float
    view: str
    centers: tuple[str, ...]  # anchor adları (çok kaynaklı Dijkstra)
    radius_mm: float
    direction: str  # "z" | "radial_x" | "rotate" | "length" | "down" | "deviation"
    peak: float = 1.0
    aniso: tuple[float, float, float] = (1.0, 1.0, 1.0)  # uzaklık metriğinde x, y, z ölçeği (>1 → o eksende dar)
    taper: bool = False  # orta hatta ağırlık → 0 (radial_x)
    lever: bool = False  # rotate: w ·= min(1, ρ_uç/ρ) → uçtan uzak (sırt) vertex'ler uçtan fazla hareket etmez
    fade_below_mm: float = 0.0  # rotate: pivot'un bu kadar altında ağırlık → 0 (üst dudak dönmez)
    extra: dict = field(default_factory=dict)


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("dorsal_hump", "Burun sırtı kemeri", "mm", -5, 4, "right90", ("rhinion",), 28, "z", aniso=(1.6, 0.8, 1.0)),
    ToolSpec("tip_projection", "Burun ucu çıkıklığı", "mm", -5, 5, "right90", ("pronasale",), 30, "z"),
    ToolSpec("tip_rotation", "Burun ucu kalkıklığı", "deg", -25, 25, "right90", ("pronasale",), 55, "rotate", lever=True,
             fade_below_mm=8),
    ToolSpec("tip_width", "Burun ucu genişliği", "mm", -3.5, 2, "front", ("tip_l", "tip_r"), 10, "radial_x", peak=0.5,
             taper=True),
    ToolSpec("alar_base_width", "Kanat tabanı genişliği", "mm", -5, 4, "bottom", ("alar_base_l", "alar_base_r"), 11.5,
             "radial_x", peak=0.5, taper=True),
    ToolSpec("dorsal_width", "Burun sırtı genişliği", "mm", -1.5, 1.5, "front", ("dorsum_l", "dorsum_r"), 10, "radial_x",
             peak=0.5, aniso=(1.0, 0.6, 1.0), taper=True),
    ToolSpec("radix", "Burun kökü", "mm", -4, 3.5, "right90", ("nasion",), 18, "z", aniso=(1.2, 1.0, 1.0)),
    ToolSpec("nose_length", "Burun uzunluğu", "mm", -6, 6, "right90", ("pronasale",), 36, "length"),
    ToolSpec("columella", "Delikler arası köprü", "mm", -4, 3.5, "right90", ("columella",), 24, "down", aniso=(2.0, 1.0, 1.0)),
    ToolSpec("alar_flare", "Kanat açıklığı", "mm", -4, 4, "bottom", ("alare_l", "alare_r"), 7, "radial_x", peak=0.5, taper=True),
    ToolSpec("deviation", "Eğrilik düzeltme", "%", 0, 100, "front", ("@midline",), 14, "deviation"),
    ToolSpec("supratip", "Uç üstü çukurluğu", "mm", -4, 2.5, "right45", ("supratip",), 9, "z"),
)
TOOL_BY_ID = {t.id: t for t in TOOLS}
assert tuple(t.id for t in TOOLS) == CORE_TOOL_IDS + EXTRA_TOOL_IDS


@lru_cache(maxsize=1)
def load_anchors() -> dict:
    """nose_anchors.json: {"anchors": {ad: indeks}, "midline": [...], "mean_nose_length_m": ...}."""
    return json.loads(ANCHORS_PATH.read_text(encoding="utf-8"))


def _edges(faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces, dtype=np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def geodesic(vertices: np.ndarray, edges: np.ndarray, sources, limit: float) -> np.ndarray:
    """Kenar grafiğinde kaynaklardan en kısa yol uzunluğu; limit ötesi = inf."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(vertices)
    w = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    g = coo_matrix((w, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    return dijkstra(g, directed=False, indices=list(sources), limit=limit, min_only=True)


def region_distance(vertices: np.ndarray, edges: np.ndarray, sources, r: float, aniso=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Kaynaklara en küçük anizotropik 3B uzaklık; yüzeyden 2r içinde erişilemeyen vertex'ler inf."""
    reach = np.isfinite(geodesic(vertices, edges, sources, 2 * r))
    d = np.full(len(vertices), np.inf)
    idx = np.where(reach)[0]
    diff = (vertices[idx, None, :] - vertices[None, list(sources), :]) * np.asarray(aniso)
    d[idx] = np.linalg.norm(diff, axis=2).min(1)
    return d


def midline_x(vertices: np.ndarray, midline: list[int]) -> callable:
    """Orta hat eğrisi x(y): profil vertex'lerinin x'i, 3'lü hareketli ortalama ile yumuşatılmış; uçlarda sabit."""
    P = vertices[np.asarray(midline)]
    o = np.argsort(P[:, 1])
    y, x = P[o, 1], P[o, 0]
    if len(x) >= 3:
        x = np.convolve(np.pad(x, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return lambda q: np.interp(q, y, x)


def _falloff(d: np.ndarray, r: float) -> np.ndarray:
    return np.where(d < r, (1 - np.square(d / r)) ** 2, 0.0)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build_tool(spec: ToolSpec, V: np.ndarray, edges: np.ndarray, A: dict, midline: list[int], k: float) -> dict:
    """Tek araç: vertices, weights, direction (sözleşme alanları)."""
    r = spec.radius_mm * MM * k
    sources = midline if spec.centers == ("@midline",) else [A[c] for c in spec.centers]
    d = region_distance(V, edges, sources, r, spec.aniso)
    w = spec.peak * _falloff(d, r)
    xm = midline_x(V, midline)
    if spec.taper:  # orta hatta doğru DOĞRUSAL azalma: sign(x)·w ∝ x → orta hattan geçişte sürekli, düzgün sıkışma
        x_peak = np.mean([abs(V[i, 0]) for i in sources])
        w = w * np.minimum(np.abs(V[:, 0]) / x_peak, 1.0)
    if spec.direction == "rotate":
        piv = V[A["subnasale"]]
        if spec.lever:  # dönme yer değiştirmesi ≈ ρ·θ·w: uzak kolda ağırlık gradyanı gerilme yapar
            rho_tip = np.linalg.norm(V[A["pronasale"]] - piv)
            w = w * np.minimum(1.0, rho_tip / np.maximum(np.linalg.norm(V - piv, axis=1), 1e-9))
        if spec.fade_below_mm > 0:
            fade = spec.fade_below_mm * MM * k
            w = w * _smoothstep((V[:, 1] - piv[1] + fade) / fade)
    idx = np.where(w > W_MIN)[0]
    w = w[idx]
    for c in sources if spec.centers != ("@midline",) else ():
        w[idx == c] = spec.peak  # tepe vertex'i tam değerde (sayısal güvence)

    if spec.direction == "z":
        direction = {"type": "axis", "axis": [0.0, 0.0, 1.0]}
    elif spec.direction == "down":
        direction = {"type": "axis", "axis": [0.0, -1.0, 0.0]}
    elif spec.direction == "length":
        a = V[A["pronasale"]] - V[A["nasion"]]
        direction = {"type": "axis", "axis": [round(float(c), 6) for c in a / np.linalg.norm(a)]}
    elif spec.direction == "radial_x":
        direction = {"type": "radial_x"}
    elif spec.direction == "rotate":
        direction = {"type": "rotate", "axis": [-1.0, 0.0, 0.0], "pivot_vertex": int(A["subnasale"])}
    elif spec.direction == "deviation":
        direction = {"type": "axis", "axis": [1.0, 0.0, 0.0],
                     "offsets_m": [round(float(-xm(V[i, 1])), 7) for i in idx]}
    else:
        raise ValueError(spec.direction)
    return {
        "id": spec.id, "label_tr": spec.label_tr, "unit": spec.unit, "min": spec.min, "max": spec.max, "default": 0,
        "view": spec.view, "symmetric": spec.direction != "deviation",
        "vertices": [int(i) for i in idx], "weights": [round(float(x), 5) for x in w], "direction": direction,
    }


def build_nose_regions(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Fit edilmiş mesh için nose_regions.json içeriğini üretir.

    Args:
        vertices: (5023, 3) metre (fit çerçevesi veya metrik ölçekli; orijin gözlerin ortası).
        faces: (F, 3).

    Returns:
        {"version": 1, "units": "meters", "vertex_count": 5023, "landmarks": {...}, "tools": [...]}
    """
    V = np.asarray(vertices, dtype=np.float64)
    if V.shape != (5023, 3):  # main.py bunu STUB sayar (sahte/FLAME dışı mesh'lerle testler)
        raise NotImplementedError(f"yalnızca FLAME topolojisi (5023, 3) destekleniyor, geldi {V.shape}")
    doc = load_anchors()
    A, midline = doc["anchors"], doc["midline"]
    k = float(np.clip(np.linalg.norm(V[A["pronasale"]] - V[A["nasion"]]) / doc["mean_nose_length_m"], 0.8, 1.25))
    edges = _edges(faces)
    return {
        "version": 1, "units": "meters", "vertex_count": 5023,
        "landmarks": {name: int(i) for name, i in A.items()},
        "tools": [build_tool(t, V, edges, A, midline, k) for t in TOOLS],
    }


# ----------------------------------------------------------------------------- referans uygulama
def _rotate(P: np.ndarray, axis: np.ndarray, deg: np.ndarray) -> np.ndarray:
    """Rodrigues: P (n,3) noktalarını birim eksen etrafında deg (n,) derece döndürür."""
    a = axis / np.linalg.norm(axis)
    th = np.radians(deg)[:, None]
    return P * np.cos(th) + np.cross(a, P) * np.sin(th) + a * (P @ a)[:, None] * (1 - np.cos(th))


def tool_displacement(base: np.ndarray, regions: dict, tool: dict, value: float) -> np.ndarray:
    """Tek aracın (5023, 3) yer değiştirmesi (metre). Frontend bunu birebir taşır."""
    D = np.zeros_like(base, dtype=np.float64)
    idx = np.asarray(tool["vertices"], dtype=np.int64)
    w = np.asarray(tool["weights"], dtype=np.float64)
    dr = tool["direction"]
    if tool["unit"] == "deg":
        pivot = base[dr["pivot_vertex"]]
        P = base[idx] - pivot
        D[idx] = _rotate(P, np.asarray(dr["axis"], float), value * w) - P
    elif tool["unit"] == "%":
        D[idx] = (value / 100.0) * (np.asarray(dr["offsets_m"]) * w)[:, None] * np.asarray(dr["axis"], float)
    elif dr["type"] == "radial_x":
        D[idx, 0] = value * MM * w * np.sign(base[idx, 0])
    elif dr["type"] == "axis":
        D[idx] = value * MM * w[:, None] * np.asarray(dr["axis"], float)
    else:
        raise ValueError(f"desteklenmeyen yön: {dr}")
    return D


def apply_tools(base: np.ndarray, regions: dict, values: dict[str, float]) -> np.ndarray:
    """final = base + Σ araç yer değiştirmesi (her biri base üzerinden; sıra bağımsız)."""
    base = np.asarray(base, dtype=np.float64)
    out = base.copy()
    for tool in regions["tools"]:
        v = values.get(tool["id"], 0.0)
        if v:
            out += tool_displacement(base, regions, tool, v)
    return out
