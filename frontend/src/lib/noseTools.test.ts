import { describe, expect, it } from 'vitest';
import golden from './__fixtures__/noseTools.golden.json';
import {
  FLAME_VERTEX_COUNT,
  applyTools,
  applyToolsInto,
  buildChangesJson,
  seamMapFromPositions,
  type NoseRegions,
} from './noseTools';

interface GoldenCase {
  name: string;
  edits: Record<string, number>;
  moved: number[];
  expected: number[][];
}
interface GoldenHead {
  name: string;
  vertex_count: number;
  base_vertices: number[];
  base: number[][];
  regions: NoseRegions;
  cases: GoldenCase[];
}
const TOL = golden.tolerance_m;
const heads = golden.heads as unknown as GoldenHead[];

/** Tam boy base: altın veride olmayan vertex'ler 0 (deformasyon yalnızca bölge vertex'lerine ve pivota bağlı). */
function basePositions(h: GoldenHead, extra = 0): Float32Array {
  const P = new Float32Array(3 * (h.vertex_count + extra));
  h.base_vertices.forEach((v, k) => P.set(h.base[k], 3 * v));
  return P;
}

describe.each(heads.map((h) => [h.name, h] as const))('altın veri: %s', (_name, h) => {
  const base = basePositions(h);

  it.each(h.cases.map((c) => [c.name, c] as const))('%s Python ile 1e-6 m içinde aynı', (_n, c) => {
    const out = applyTools(base, h.regions, c.edits);
    const moved = new Set(c.moved);
    let worst = 0;
    c.moved.forEach((v, k) => {
      for (let a = 0; a < 3; a++) worst = Math.max(worst, Math.abs(out[3 * v + a] - c.expected[k][a]));
    });
    expect(worst).toBeLessThan(TOL);
    for (let v = 0; v < h.vertex_count; v++) {
      if (moved.has(v)) continue;
      for (let a = 0; a < 3; a++) expect(out[3 * v + a]).toBe(base[3 * v + a]); // dokunulmayanlar aynen kalır
    }
  });

  it('base değişmez, applyToolsInto aynı sonucu verir', () => {
    const copy = base.slice();
    const c = h.cases.find((x) => x.name === 'combo3')!;
    const a = applyTools(base, h.regions, c.edits);
    const b = applyToolsInto(new Float32Array(base.length), base, h.regions, c.edits);
    expect(base).toEqual(copy);
    expect(b).toEqual(a);
    expect(() => applyToolsInto(base, base, h.regions, c.edits)).toThrow();
  });

  it('boş düzenleme → base', () => {
    expect(applyTools(base, h.regions, {})).toEqual(base);
    expect(applyTools(base, h.regions, { dorsal_hump: 0, bilinmeyen: 3 })).toEqual(base);
  });

  it('dikiş kopyaları kaynaklarının yer değiştirmesini alır (head_seams duplicate_of ve GLB konumundan)', () => {
    const lm = h.regions.landmarks;
    const src = [lm.pronasale, lm.alar_base_l, lm.rhinion];
    const P = basePositions(h, src.length);
    src.forEach((s, k) => P.copyWithin(3 * (FLAME_VERTEX_COUNT + k), 3 * s, 3 * s + 3));
    const edits = { tip_rotation: 12, alar_base_width: -3, dorsal_hump: -4 };
    for (const dup of [src, seamMapFromPositions(P)]) {
      expect(Array.from(dup)).toEqual(src);
      const out = applyTools(P, h.regions, edits, dup);
      src.forEach((s, k) => {
        const d = 3 * (FLAME_VERTEX_COUNT + k);
        expect(Array.from(out.subarray(d, d + 3))).toEqual(Array.from(out.subarray(3 * s, 3 * s + 3)));
        expect(out[d] !== P[d] || out[d + 1] !== P[d + 1] || out[d + 2] !== P[d + 2]).toBe(true);
      });
    }
    const noMap = applyTools(P, h.regions, edits); // harita yoksa kopyalar yerinde kalır
    expect(Array.from(noMap.subarray(3 * FLAME_VERTEX_COUNT))).toEqual(Array.from(P.subarray(3 * FLAME_VERTEX_COUNT)));
  });
});

describe('buildChangesJson', () => {
  const regions = heads[0].regions;

  it('sözleşme alanları + Türkçe etiketli edits, yalnızca sıfırdan farklı araçlar', () => {
    const now = new Date(2026, 11, 6, 12, 45, 0);
    const j = buildChangesJson('m1', regions, { tip_rotation: 5, dorsal_hump: -2, tip_width: 0 },
      [{ t: 0, tool: 'dorsal_hump', value: -2 }], now);
    expect(Object.keys(j).sort()).toEqual(['edits', 'exported_at', 'history', 'model_id', 'tools', 'units']);
    expect(j.tools).toEqual({ dorsal_hump: -2, tip_rotation: 5 });
    expect(j.units).toEqual({ dorsal_hump: 'mm', tip_rotation: 'deg' });
    expect(j.edits).toEqual([
      { tool: 'dorsal_hump', label: 'Burun sırtı kemeri', value: -2, unit: 'mm' },
      { tool: 'tip_rotation', label: 'Burun ucu kalkıklığı', value: 5, unit: 'deg' },
    ]);
    expect(j.exported_at).toMatch(/^2026-12-06T12:45:00[+-]\d{2}:\d{2}$/);
    expect(j.history).toHaveLength(1);
  });
});
