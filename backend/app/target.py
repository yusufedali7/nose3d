"""Hedef çözücü: burun ölçümlerini bir hedefe yaklaştıran 12 araç değerini hesaplar (TASLAK; hiçbir şey uygulanmaz).

Mod A (photo)    : hedef = mevcut + s·(referans − mevcut); referans = örnek fotoğraftan GÜVENİLİR ölçümler.
Mod B (reference): ölçüm [lo, hi] içindeyse terim yok; dışındaysa aralığın biraz içi hedeftir (pay = TOL, en fazla
                   aralığın %25'i). Tüm ölçümler aralıktaysa hiçbir araç değişmez (aralık = referans aralığı).

Yöntem: araçlar neredeyse doğrusal → ölçüm Jacobian'ı J = ∂m/∂x sonlu farkla (apply_tools) bir kez hesaplanır,
doğrusal model üzerinde scipy.optimize.least_squares (bounds = araç min/max) çözülür; çözümde bir kez yeniden
doğrusallaştırılıp tekrar çözülür (döndürme aracı ve oranlar hafif doğrusal değil). Amaç:
    Σ w_m·((m(x) − t_m)/σ_m)²  +  λ·Σ((x_i − x0_i)/range_i)²
σ_m ölçüm ölçeği (açı 5°, oran 0.05) → farklı birimler aynı ağırlıkta. Düzenlileştirme MEVCUT değerlere (x0) göredir:
"en az değişiklik" kullanıcının şu anki modelinden ölçülür; böylece aralık içindeki ölçümlere hiç dokunulmaz.
Ardından budama: aralığının %5'inden az değişen araçlar sabitlenip kalanlarla yeniden çözülür (en az araç).
Sonuç araç step'ine yuvarlanır ve ölçümler yuvarlanmış değerlerle YENİDEN hesaplanır.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares

from . import nose_metrics as nm
from .nose_regions import apply_tools

STEP = {"mm": 0.1, "deg": 0.5, "%": 1.0}
SIGMA = {"deg": 5.0, "ratio": 0.05}
LAMBDA = 0.02
FD_H = {"mm": 0.5, "deg": 2.0, "%": 10.0}
# "ulaşıldı" toleransı (yuvarlama sonrası)
TOL = {"deg": 1.0, "ratio": 0.01}
# Budama: aralığının %5'inden az değişen araç x0'da sabitlenir, kalanlarla yeniden çözülür (L2 değişikliği araçlara
# yayar; kullanıcı için "en az araç" daha anlaşılır).
PRUNE_REL = 0.05


def _round_step(x: float, unit: str) -> float:
    s = STEP.get(unit, 0.1)
    return round(round(x / s) * s, 6)


class Problem:
    """Taban mesh + bölgeler + o anki araç değerleri."""

    def __init__(self, base: np.ndarray, regions: dict, current: dict[str, float] | None = None) -> None:
        self.base = np.asarray(base, dtype=np.float64)
        self.regions = regions
        self.tools = [t for t in regions.get("tools", [])]
        if not self.tools:
            raise ValueError("Bu modelde burun aracı yok")
        current = current or {}
        self.ids = [t["id"] for t in self.tools]
        self.units = [t["unit"] for t in self.tools]
        self.lo = np.array([float(t["min"]) for t in self.tools])
        self.hi = np.array([float(t["max"]) for t in self.tools])
        self.x0 = np.clip([float(current.get(i, t.get("default", 0.0))) for i, t in zip(self.ids, self.tools)],
                          self.lo, self.hi)

    def metrics(self, x: np.ndarray) -> np.ndarray:
        V = apply_tools(self.base, self.regions, dict(zip(self.ids, map(float, x))))
        return nm.mesh_values(V)

    def jacobian(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(m(x), J) — merkezi fark; sınırda tek yönlü."""
        m0 = self.metrics(x)
        J = np.zeros((len(m0), len(x)))
        for j, unit in enumerate(self.units):
            h = FD_H.get(unit, 0.5)
            xp, xm = x.copy(), x.copy()
            xp[j] = min(x[j] + h, self.hi[j])
            xm[j] = max(x[j] - h, self.lo[j])
            if xp[j] - xm[j] < 1e-9:
                continue
            J[:, j] = (self.metrics(xp) - self.metrics(xm)) / (xp[j] - xm[j])
        return m0, J


def solve(problem: Problem, targets: dict[str, float] | None = None,
          ranges: dict[str, tuple[float, float]] | None = None, weights: dict[str, float] | None = None) -> dict:
    """targets: {ölçüm: hedef} (Mod A) veya ranges: {ölçüm: (lo, hi)} (Mod B). Bilinmeyen ölçümler yok sayılır."""
    t0 = time.perf_counter()
    ids = list(nm.ALL_METRICS)
    weights = weights or {}
    sigma = np.array([SIGMA["deg" if nm.METRIC_INFO[k]["unit"] == "deg" else "ratio"] for k in ids])
    rng = np.maximum(problem.hi - problem.lo, 1e-9)
    x0 = problem.x0.copy()
    m_before, J = problem.jacobian(x0)

    active = [k for k in ids if (targets and k in targets) or (ranges and k in ranges)]
    w = np.array([np.sqrt(weights.get(k, 1.0)) if k in active else 0.0 for k in ids])
    t_vec = np.array([float(targets[k]) if targets and k in targets else np.nan for k in ids])
    lo_vec = np.array([ranges[k][0] if ranges and k in ranges else -np.inf for k in ids])
    hi_vec = np.array([ranges[k][1] if ranges and k in ranges else np.inf for k in ids])
    # Aralık modunda çözücü aralığın biraz İÇİNİ hedefler (pay = tolerans, en fazla aralığın %25'i): düzenlileştirme
    # sonucu sınırın hemen dışına çekmesin; yoksa uygulanmış modelde ikinci hesap yine araç değiştirir.
    tol_vec = np.array([TOL["deg" if nm.METRIC_INFO[k]["unit"] == "deg" else "ratio"] for k in ids])
    margin = np.where(np.isfinite(hi_vec - lo_vec), np.minimum(tol_vec, 0.25 * (hi_vec - lo_vec)), 0.0)
    lo_aim, hi_aim = lo_vec + margin, hi_vec - margin

    def metric_residual(m: np.ndarray, aim: bool = False) -> np.ndarray:
        if targets:
            r = np.where(np.isnan(t_vec), 0.0, m - np.nan_to_num(t_vec))
        else:  # aralık: içindeyse 0, dışındaysa en yakın sınıra uzaklık (ikisinden biri her zaman 0)
            lo, hi = (lo_aim, hi_aim) if aim else (lo_vec, hi_vec)
            r = np.maximum(lo - m, 0.0) + np.maximum(m - hi, 0.0)
        return w * r / sigma

    def run(x_lin: np.ndarray, m_lin: np.ndarray, J_lin: np.ndarray, x_start: np.ndarray, free: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(free)  # yalnızca serbest araçlar çözülür; diğerleri x0'da kalır

        def full(z):
            x = x0.copy()
            x[idx] = z
            return x

        def fun(z):
            x = full(z)
            m = m_lin + J_lin @ (x - x_lin)
            return np.concatenate([metric_residual(m, aim=True), np.sqrt(LAMBDA) * (x - x0) / rng])

        # Başlangıç sınırın TAM üstündeyse (ör. deviation=0=min) trf ilk adımda duruyor: kesin içeriden başlat.
        lo, hi, eps = problem.lo[idx], problem.hi[idx], 1e-6 * rng[idx]
        z = least_squares(fun, np.clip(x_start[idx], lo + eps, hi - eps), bounds=(lo, hi),
                          method="trf", xtol=1e-10, ftol=1e-10, max_nfev=200).x
        return full(z)

    def solve_free(free: np.ndarray) -> np.ndarray:
        x = run(x0, m_before, J, x0, free)
        m1, J1 = problem.jacobian(x)  # yeniden doğrusallaştır
        return run(x, m1, J1, x, free)

    x = x0
    if active and np.any(metric_residual(m_before) != 0):  # karar ASIL aralıkla: içindeyse hiçbir araç değişmez
        x = solve_free(np.ones(len(x0), dtype=bool))
        small = np.abs(x - x0) / rng < PRUNE_REL
        if small.any() and not small.all():
            x = solve_free(~small)

    x_round = np.array([_round_step(v, u) for v, u in zip(x, problem.units)])
    x_round = np.clip(x_round, problem.lo, problem.hi)
    # yuvarlama gürültüsü: x0'dan bir step'ten az uzaklaşan araç değişmemiş sayılır
    for j, u in enumerate(problem.units):
        if abs(x_round[j] - x0[j]) < STEP.get(u, 0.1) - 1e-9:
            x_round[j] = x0[j]
    m_after = problem.metrics(x_round)

    metrics, unreachable = [], []
    for i, k in enumerate(ids):
        info = nm.METRIC_INFO[k]
        tol = TOL["deg" if info["unit"] == "deg" else "ratio"]
        row = {"id": k, "label": info["label"], "unit": info["unit"], "before": round(float(m_before[i]), 4),
               "after": round(float(m_after[i]), 4), "used": k in active}
        if targets and k in targets:
            row["target"] = round(float(targets[k]), 4)
            row["reachable"] = bool(abs(m_after[i] - targets[k]) <= tol)
        elif ranges and k in ranges:
            lo, hi = ranges[k]
            row["range"] = [lo, hi]
            row["target"] = round(float(min(max(m_before[i], lo), hi)), 4)
            row["reachable"] = bool(lo - tol <= m_after[i] <= hi + tol)
        else:
            row["target"] = None
            row["reachable"] = None
        if row["reachable"] is False:
            unreachable.append(k)
        metrics.append(row)

    at_limit = [problem.ids[j] for j in range(len(x_round))
                if abs(x_round[j] - x0[j]) > 1e-9 and (abs(x_round[j] - problem.lo[j]) < 1e-9 or abs(x_round[j] - problem.hi[j]) < 1e-9)]
    warnings = []
    if unreachable:
        warnings.append("Bazı ölçümler araç sınırları içinde hedefe ulaşamadı: "
                        + ", ".join(nm.METRIC_INFO[k]["label"] for k in unreachable) + ".")
    if at_limit:
        warnings.append("Sınıra takılan araçlar: " + ", ".join(at_limit) + ".")

    resid = metric_residual(m_after)
    return {
        "tools": {i: float(v) for i, v in zip(problem.ids, x_round)},
        "changed": {i: {"from": float(a), "to": float(b)} for i, a, b in zip(problem.ids, x0, x_round) if abs(a - b) > 1e-9},
        "metrics": metrics,
        "residual": round(float(np.sqrt(np.mean(resid[w > 0] ** 2))) if np.any(w > 0) else 0.0, 4),
        "unreachable": unreachable,
        "tools_at_limit": at_limit,
        "warnings": warnings,
        "ms": round((time.perf_counter() - t0) * 1000),
    }


def photo_targets(current: np.ndarray, reference: dict[str, nm.Metric], strength: float) -> dict[str, float]:
    """Mod A: yalnızca güvenilir referans ölçümleri; hedef = mevcut + s·(ref − mevcut)."""
    s = float(np.clip(strength, 0.0, 1.0))
    cur = dict(zip(nm.ALL_METRICS, current))
    return {k: cur[k] + s * (m.value - cur[k]) for k, m in reference.items() if m.reliable and m.value is not None}


def mesh_targets(current_V: np.ndarray, target_V: np.ndarray, strength: float
                 ) -> tuple[dict[str, float], dict[str, str], dict[str, nm.Metric]]:
    """Mod A (hedef fotoğraflar rekonstrüksiyonla): iki mesh de AYNI tanımla (nm.from_mesh) ölçülür.

    Dönüş: (hedefler, hedef dışı {ölçüm: neden}, hedef mesh ölçümleri). Herhangi bir tarafta güvenilmez çıkan ölçüm
    hedefe katılmaz. Hedef = mevcut + s·(hedef mesh − mevcut)."""
    cur, tgt = nm.from_mesh(current_V), nm.from_mesh(target_V)
    excluded: dict[str, str] = {}
    for k in nm.ALL_METRICS:
        if not cur[k].reliable:
            excluded[k] = "Bu modelde: " + cur[k].reason
        elif not tgt[k].reliable:
            excluded[k] = "Hedef modelde: " + tgt[k].reason
    s = float(np.clip(strength, 0.0, 1.0))
    targets = {k: cur[k].value + s * (tgt[k].value - cur[k].value) for k in nm.ALL_METRICS if k not in excluded}
    return targets, excluded, tgt

