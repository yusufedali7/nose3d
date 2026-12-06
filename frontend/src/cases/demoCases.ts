/**
 * Doktorun önceki vakaları — ŞİMDİLİK SABİT DEMO LİSTESİ (gerçek hasta verisi yok).
 * Değerler contracts/nose_regions.schema.json araç kimlikleriyle yazılır (mm / derece / %).
 * Hastaya uygulanırken yüklenen modelin araç sınırlarına göre kısıtlanır.
 */

export type CaseSketch = 'profile' | 'front'

export interface DemoCase {
  id: string
  title: string
  summary: string
  sketch: CaseSketch
  changes: Record<string, number>
  /** Doktorun gerçek öncesi/sonrası fotoğrafları (public/cases/… — git'e girmez). Öncelik 1. */
  photos?: { before: string; after: string }
  /** Kişi yapay zekâ ile üretilmiş (gerçek değil): galeri "onaylı" demez, açıkça yapay olduğunu yazar. */
  synthetic?: boolean
  /** Uygulamada üretilmiş dokulu 3D kafa (ör. backend /outputs/<model_id>/…). Öncelik 2; yoksa ortalama örnek kafa. */
  model?: { glb_url: string; nose_regions_url: string }
}

const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')

/** Gerçek vakalar git'e girmeyen cases.local.json'da durur; yoksa depodaki demo cases.json okunur. */
export const CASE_SOURCES = ['/cases.local.json', '/cases.json']

/** Galeri, model yüklenmeden önce de araç adını ve birimini gösterebilsin diye. */
export const TOOL_INFO: Record<string, { label: string; unit: 'mm' | 'deg' | '%' }> = {
  dorsal_hump: { label: 'Burun sırtı kemeri', unit: 'mm' },
  tip_projection: { label: 'Burun ucu çıkıklığı', unit: 'mm' },
  tip_rotation: { label: 'Burun ucu kalkıklığı', unit: 'deg' },
  tip_width: { label: 'Burun ucu genişliği', unit: 'mm' },
  alar_base_width: { label: 'Kanat tabanı genişliği', unit: 'mm' },
  dorsal_width: { label: 'Burun sırtı genişliği', unit: 'mm' },
  radix: { label: 'Burun kökü', unit: 'mm' },
  nose_length: { label: 'Burun uzunluğu', unit: 'mm' },
  columella: { label: 'Delikler arası köprü', unit: 'mm' },
  alar_flare: { label: 'Kanat açıklığı', unit: 'mm' },
  deviation: { label: 'Eğrilik düzeltme', unit: '%' },
  supratip: { label: 'Uç üstü çukurluğu', unit: 'mm' },
}

/** Yedek liste: public/cases.json okunamazsa kullanılır (asıl kaynak JSON dosyasıdır). */
export const DEMO_CASES: DemoCase[] = [
  {
    id: 'demo-hump',
    title: 'Kemer alma',
    summary: 'Burun sırtındaki kemer düzeltildi, uç üstü hafif çukurlaştırıldı.',
    sketch: 'profile',
    changes: { dorsal_hump: -3, supratip: -1 },
  },
  {
    id: 'demo-tip-lift',
    title: 'Burun ucu kaldırma',
    summary: 'Düşük burun ucu yukarı döndürüldü ve biraz öne alındı.',
    sketch: 'profile',
    changes: { tip_rotation: 10, tip_projection: 1 },
  },
  {
    id: 'demo-shorten',
    title: 'Kısaltma ve kemer',
    summary: 'Uzun burun kısaltıldı, kemer alındı, uç hafif kaldırıldı.',
    sketch: 'profile',
    changes: { nose_length: -3, dorsal_hump: -2, tip_rotation: 6 },
  },
  {
    id: 'demo-tip-narrow',
    title: 'Uç inceltme',
    summary: 'Geniş burun ucu inceltildi, kanatlar biraz toplandı.',
    sketch: 'front',
    changes: { tip_width: -2, alar_flare: -1.5 },
  },
  {
    id: 'demo-alar',
    title: 'Kanat daraltma',
    summary: 'Burun kanatlarının tabanı daraltıldı.',
    sketch: 'front',
    changes: { alar_base_width: -3, alar_flare: -2 },
  },
  {
    id: 'demo-deviation',
    title: 'Eğrilik düzeltme',
    summary: 'Yana eğik burun sırtı ortalandı ve hafif inceltildi.',
    sketch: 'front',
    changes: { deviation: 70, dorsal_width: -0.5 },
  },
]

/** "−3,0 mm", "+10°", "70 %" */
export function formatCaseValue(toolId: string, value: number): string {
  const unit = TOOL_INFO[toolId]?.unit ?? 'mm'
  const body = Math.abs(value).toFixed(unit === 'mm' ? 1 : 0).replace('.', ',')
  const sign = value < 0 ? '−' : value > 0 && unit !== '%' ? '+' : ''
  return unit === 'deg' ? `${sign}${body}°` : `${sign}${body} ${unit}`
}

/** public/cases.json'daki bir girdiyi doğrular; bilinmeyen araç, sayı olmayan değer veya eksik alan varsa atılır. */
export function parseCases(raw: unknown): DemoCase[] {
  const list = (raw && typeof raw === 'object' && Array.isArray((raw as { cases?: unknown }).cases)) ? (raw as { cases: unknown[] }).cases : []
  const out: DemoCase[] = []
  for (const item of list) {
    if (!item || typeof item !== 'object') continue
    const c = item as Record<string, unknown>
    if (typeof c.id !== 'string' || typeof c.title !== 'string' || typeof c.summary !== 'string') continue
    if (c.sketch !== 'profile' && c.sketch !== 'front') continue
    if (!c.changes || typeof c.changes !== 'object') continue
    const changes: Record<string, number> = {}
    let ok = true
    for (const [k, v] of Object.entries(c.changes as Record<string, unknown>)) {
      if (!(k in TOOL_INFO) || typeof v !== 'number' || !Number.isFinite(v)) { ok = false; break }
      changes[k] = v
    }
    if (ok && Object.keys(changes).length > 0) {
      const item: DemoCase = { id: c.id, title: c.title, summary: c.summary, sketch: c.sketch, changes }
      const photos = parsePhotos(c.photos)
      if (photos) item.photos = photos
      const model = parseModel(c.model_id, c.model)
      if (model) item.model = model
      if (c.synthetic === true) item.synthetic = true
      out.push(item)
    }
  }
  return out
}

/** "photos": { "before": "/cases/x/once.jpg", "after": "/cases/x/sonra.jpg" } — ikisi de olmalı. */
function parsePhotos(raw: unknown): DemoCase['photos'] {
  if (!raw || typeof raw !== 'object') return undefined
  const p = raw as Record<string, unknown>
  return typeof p.before === 'string' && typeof p.after === 'string' && p.before && p.after
    ? { before: p.before, after: p.after }
    : undefined
}

/** "model_id": "20261206-…" (backend /outputs) veya "model": { "glb_url", "nose_regions_url" }. */
function parseModel(modelId: unknown, raw: unknown): DemoCase['model'] {
  if (typeof modelId === 'string' && /^[\w-]+$/.test(modelId)) {
    return {
      glb_url: `${API_BASE_URL}/outputs/${modelId}/head.glb`,
      nose_regions_url: `${API_BASE_URL}/outputs/${modelId}/nose_regions.json`,
    }
  }
  if (!raw || typeof raw !== 'object') return undefined
  const m = raw as Record<string, unknown>
  return typeof m.glb_url === 'string' && typeof m.nose_regions_url === 'string'
    ? { glb_url: m.glb_url, nose_regions_url: m.nose_regions_url }
    : undefined
}

/**
 * Vakaları sırayla CASE_SOURCES'tan yükler (ilk geçerli liste kazanır); hiçbiri olmazsa DEMO_CASES.
 * Not: Vite, olmayan dosya için index.html döndürebilir; JSON okunamazsa sıradakine geçilir.
 */
export async function loadCases(sources = CASE_SOURCES): Promise<DemoCase[]> {
  for (const url of sources) {
    try {
      const res = await fetch(url, { cache: 'no-cache' })
      if (!res.ok) continue
      const cases = parseCases(await res.json())
      if (cases.length > 0) return cases
    } catch {
      // sıradaki kaynağa geç
    }
  }
  return DEMO_CASES
}
