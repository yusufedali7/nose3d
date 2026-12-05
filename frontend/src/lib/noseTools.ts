/**
 * Burun araçları — deformasyon (backend/app/nose_regions.py `apply_tools` ile birebir).
 *
 * Sahibi: A (C'nin kaydırıcıları için). Saf fonksiyonlar: React/three bağımlılığı yok.
 * Sözleşmeler: contracts/nose_regions.schema.json (girdi), contracts/changes.schema.json (dışa aktarma).
 *
 * final = base + Σ_araç d_araç — her araç BASE üzerinden hesaplanır → sıra bağımsız, undo/reset kolay.
 *   mm + axis     : d_i = value · 1e-3 · w_i · axis
 *   mm + radial_x : d_i = value · 1e-3 · w_i · (sign(x_i), 0, 0)   (genişlikte tepe w = 0.5 → değer = TOPLAM genişlik)
 *   deg + rotate  : vertex, pivot = base[pivot_vertex] (subnasale) etrafında, axis ekseninde (sağ el kuralı)
 *                   value · w_i derece döner; axis = (−1,0,0) → + değer uç YUKARI
 *   %  + axis     : d_i = value / 100 · offsets_m[i] · w_i · axis   (sapma düzeltme)
 * Birim metre, Y yukarı, Z öne, FLAME vertex sırası: i < 5023 FLAME vertex i; UV dikiş kopyaları sonra gelir
 * ve kaynaklarının yer değiştirmesini aynen alır (yırtılma olmaz).
 */

export const FLAME_VERTEX_COUNT = 5023;
const MM = 1e-3;

export type ToolUnit = 'mm' | 'deg' | '%';
export type View = 'front' | 'right45' | 'right90' | 'left45' | 'left90' | 'bottom';

export interface ToolDirection {
  type: 'axis' | 'normal' | 'radial_x' | 'rotate';
  axis?: number[];
  /** rotate: dönme merkezi vertex'i (subnasale). */
  pivot_vertex?: number;
  /** sapma (%): vertices ile aynı sırada, 100 %'deki x kayması (metre). */
  offsets_m?: number[];
}

export interface NoseTool {
  id: string;
  label_tr: string;
  unit: ToolUnit;
  min: number;
  max: number;
  default: number;
  view: View;
  symmetric: boolean;
  vertices: number[];
  weights: number[];
  direction: ToolDirection;
}

export interface NoseRegions {
  version: 1;
  units: 'meters';
  vertex_count: number;
  landmarks: Record<string, number>;
  tools: NoseTool[];
}

/** Araç id → değer (aracın biriminde). Eksik/0 → araç uygulanmaz. */
export type Edits = Record<string, number>;

/**
 * Dikiş kopyası haritası: duplicateOf[k] = (FLAME_VERTEX_COUNT + k) numaralı vertex'in kaynak FLAME indeksi.
 * head_seams.json → `duplicate_of`; ya da `seamMapFromPositions` ile GLB'den.
 */
export type DuplicateOf = ArrayLike<number>;

/**
 * GLB konumlarından dikiş haritasını kurar: i ≥ flameCount olan her vertex, AYNI konumdaki i < flameCount
 * vertex'inin kopyasıdır (export kopyaları birebir aynı konuma yazar). Fit edilmiş kafanın GLB'si için
 * head_seams.json gerekmez. Eşi bulunamayan kopya → -1 (hareket etmez).
 */
export function seamMapFromPositions(positions: ArrayLike<number>, flameCount = FLAME_VERTEX_COUNT): Int32Array {
  const n = positions.length / 3;
  const key = (i: number) => `${positions[3 * i]},${positions[3 * i + 1]},${positions[3 * i + 2]}`;
  const first = new Map<string, number>();
  for (let i = 0; i < flameCount; i++) {
    const k = key(i);
    if (!first.has(k)) first.set(k, i);
  }
  const out = new Int32Array(Math.max(0, n - flameCount));
  for (let i = flameCount; i < n; i++) out[i - flameCount] = first.get(key(i)) ?? -1;
  return out;
}

function addToolDisplacement(D: Float64Array, base: ArrayLike<number>, tool: NoseTool, value: number): void {
  const idx = tool.vertices;
  const w = tool.weights;
  const dir = tool.direction;
  if (tool.unit === 'deg') {
    if (dir.pivot_vertex === undefined || !dir.axis) throw new Error(`${tool.id}: rotate için pivot_vertex ve axis gerekli`);
    const p = 3 * dir.pivot_vertex;
    const [px, py, pz] = [base[p], base[p + 1], base[p + 2]];
    const al = Math.hypot(dir.axis[0], dir.axis[1], dir.axis[2]);
    const [ax, ay, az] = [dir.axis[0] / al, dir.axis[1] / al, dir.axis[2] / al];
    for (let k = 0; k < idx.length; k++) {
      const j = 3 * idx[k];
      const x = base[j] - px, y = base[j + 1] - py, z = base[j + 2] - pz;
      const th = (value * w[k] * Math.PI) / 180;
      const c = Math.cos(th), s = Math.sin(th);
      const dot = ax * x + ay * y + az * z;
      // Rodrigues: P cosθ + (a × P) sinθ + a (a·P)(1 − cosθ)  −  P
      D[j] += x * c + (ay * z - az * y) * s + ax * dot * (1 - c) - x;
      D[j + 1] += y * c + (az * x - ax * z) * s + ay * dot * (1 - c) - y;
      D[j + 2] += z * c + (ax * y - ay * x) * s + az * dot * (1 - c) - z;
    }
  } else if (tool.unit === '%') {
    const off = dir.offsets_m;
    const a = dir.axis;
    if (!off || !a) throw new Error(`${tool.id}: % için offsets_m ve axis gerekli`);
    for (let k = 0; k < idx.length; k++) {
      const j = 3 * idx[k];
      const m = (value / 100) * off[k] * w[k];
      D[j] += m * a[0];
      D[j + 1] += m * a[1];
      D[j + 2] += m * a[2];
    }
  } else if (dir.type === 'radial_x') {
    for (let k = 0; k < idx.length; k++) {
      const j = 3 * idx[k];
      D[j] += value * MM * w[k] * Math.sign(base[j]);
    }
  } else if (dir.type === 'axis') {
    const a = dir.axis;
    if (!a) throw new Error(`${tool.id}: axis gerekli`);
    for (let k = 0; k < idx.length; k++) {
      const j = 3 * idx[k];
      const m = value * MM * w[k];
      D[j] += m * a[0];
      D[j + 1] += m * a[1];
      D[j + 2] += m * a[2];
    }
  } else {
    throw new Error(`${tool.id}: desteklenmeyen yön ${dir.type}`);
  }
}

/**
 * `target` = base + Σ araç yer değiştirmesi (yerinde; kaydırıcı başına yeni dizi ayırmaz).
 * target ve base aynı uzunlukta olmalı (FLAME vertex'leri + dikiş kopyaları); target === base OLAMAZ.
 */
export function applyToolsInto(
  target: Float32Array,
  basePositions: ArrayLike<number>,
  regions: NoseRegions,
  edits: Edits,
  duplicateOf?: DuplicateOf,
): Float32Array {
  if (target === (basePositions as unknown)) throw new Error('target base ile aynı dizi olamaz (base değişmemeli)');
  if (target.length !== basePositions.length) throw new Error('target ve base uzunlukları farklı');
  const nFlame = Math.min(FLAME_VERTEX_COUNT, basePositions.length / 3);
  const D = new Float64Array(3 * nFlame);
  for (const tool of regions.tools) {
    const v = edits[tool.id];
    if (v) addToolDisplacement(D, basePositions, tool, v);
  }
  for (let j = 0; j < 3 * nFlame; j++) target[j] = basePositions[j] + D[j];
  const nTotal = basePositions.length / 3;
  for (let i = nFlame; i < nTotal; i++) {
    const src = duplicateOf ? duplicateOf[i - nFlame] : -1;
    for (let c = 0; c < 3; c++) target[3 * i + c] = basePositions[3 * i + c] + (src >= 0 ? D[3 * src + c] : 0);
  }
  return target;
}

/** Yeni dizi döndüren sürüm: base + Σ araç yer değiştirmesi. */
export function applyTools(
  basePositions: Float32Array,
  regions: NoseRegions,
  edits: Edits,
  duplicateOf?: DuplicateOf,
): Float32Array {
  return applyToolsInto(new Float32Array(basePositions.length), basePositions, regions, edits, duplicateOf);
}

/** Değeri aracın [min, max] aralığına sıkıştırır. */
export function clampEdit(tool: NoseTool, value: number): number {
  return Math.min(tool.max, Math.max(tool.min, value));
}

// --------------------------------------------------------------------------- dışa aktarma (changes.json)

export interface HistoryEntry {
  /** Oturum başından beri saniye. */
  t: number;
  tool: string;
  value: number;
}

export interface EditRecord {
  tool: string;
  label: string;
  value: number;
  unit: ToolUnit;
}

/** contracts/changes.schema.json + okunur `edits` listesi (şema ek alanlara izin verir). */
export interface ChangesJson {
  model_id: string;
  exported_at: string;
  tools: Record<string, number>;
  units: Record<string, ToolUnit>;
  history: HistoryEntry[];
  edits: EditRecord[];
}

/** Yerel saat dilimiyle ISO 8601 (ör. 2026-12-06T12:45:00+03:00). */
export function isoWithOffset(d: Date): string {
  const pad = (n: number) => String(Math.trunc(Math.abs(n))).padStart(2, '0');
  const off = -d.getTimezoneOffset();
  const sign = off >= 0 ? '+' : '-';
  return (
    `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:` +
    `${pad(d.getSeconds())}${sign}${pad(off / 60)}:${pad(off % 60)}`
  );
}

/**
 * Değişiklik JSON'u: yalnızca sıfırdan farklı araçlar, nose_regions sırasıyla.
 * `edits` → [{tool, label, value, unit}] (Türkçe etiket), `tools`/`units` sözleşme alanları.
 */
export function buildChangesJson(
  modelId: string,
  regions: NoseRegions,
  edits: Edits,
  history: HistoryEntry[] = [],
  now: Date = new Date(),
): ChangesJson {
  const out: ChangesJson = { model_id: modelId, exported_at: isoWithOffset(now), tools: {}, units: {}, history, edits: [] };
  for (const tool of regions.tools) {
    const v = edits[tool.id];
    if (!v) continue;
    out.tools[tool.id] = v;
    out.units[tool.id] = tool.unit;
    out.edits.push({ tool: tool.id, label: tool.label_tr, value: v, unit: tool.unit });
  }
  return out;
}
