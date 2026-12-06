/**
 * "Hedefe benzet" çekmecesi (DENEYSEL, yalnızca doktor rolü): hedef fotoğraflardan oluşturulan modele (Mod A) veya
 * referans aralıklarına (Mod B) göre araç değerleri TASLAĞI. Mod A'da hedef ön + sağ/sol 45° (+ isteğe bağlı profiller)
 * sunucuda /reconstruct ile aynı fit'ten geçer; ölçümler iki mesh'ten aynı tanımla alınır.
 * Backend: POST /target (backend/app/main.py). Hiçbir şey otomatik uygulanmaz: kullanıcı önizler, onaylarsa uygulanır.
 *
 * Uygula: değerler App.changeTool ile SIRAYLA (her render'da bir tane) uygulanır — ChatPanel'deki kuyruk düzeni;
 * changeTool o anki toolValues'u kapanışta tuttuğu için aynı anda çağrılırsa geri alma yığını bozulur.
 * Karttaki "Geri al" uygulanan adım sayısı kadar undoChange çağırır (yine sırayla) → tek tıkla tamamı geri alınır.
 * Referans fotoğraf yalnızca bu bileşenin belleğinde (File) tutulur ve yalnızca /target isteğinde gönderilir.
 */
import { useEffect, useState } from 'react'
import type { NoseRegions, NoseTool } from '../tools/types'
import './target.css'

export type TargetMode = 'photo' | 'reference'

/** Referans aralıkları modu (3D, fotoğrafsız) varsayılan AÇIK; kapatmak: VITE_TARGET_ENABLED=0. */
export const TARGET_ENABLED = import.meta.env.VITE_TARGET_ENABLED !== '0'
export const TARGET_DISABLED_REASON = '"Hedefe benzet" bu kurulumda kapalı.'
/** Örnek fotoğraf modu (hedef fotoğraflar rekonstrüksiyonla ölçülür) varsayılan AÇIK; kapatmak: VITE_TARGET_PHOTO=0. */
export const PHOTO_ENABLED = import.meta.env.VITE_TARGET_PHOTO !== '0'
export const PHOTO_DISABLED_REASON = 'Örnek fotoğraf modu bu kurulumda kapalı'
/** Hasta rolünde özellik yok; sohbet bu cevabı verir. */
export const DOCTOR_ONLY_TR = 'Bu özellik hekiminizle birlikte kullanılır.'

type TargetView = 'front' | 'right45' | 'left45' | 'right90' | 'left90'
const TARGET_VIEWS: { id: TargetView; label: string; required: boolean }[] = [
  { id: 'front', label: 'Ön (karşıdan)', required: true },
  { id: 'right45', label: 'Sağ 45°', required: true },
  { id: 'left45', label: 'Sol 45°', required: true },
  { id: 'right90', label: 'Sağ profil (isteğe bağlı)', required: false },
  { id: 'left90', label: 'Sol profil (isteğe bağlı)', required: false },
]

// TODO(vakalar): "Vakadan seç" kaynağı — vakanın kendi modeli olursa ölçümler onun mesh'inden alınacak. Şu an
// public/cases.json'da vaka başına model yolu YOK (vakalar ortak ortalama kafa üzerinde araç değişiklikleri);
// model yolu eklenene kadar bu kaynak yazılmadı.

export interface TargetMeta {
  mode: TargetMode
  strength?: number
  preset?: 'female' | 'male'
  metrics_used: string[]
}

interface TargetMetricRow {
  id: string
  label: string
  unit: 'deg' | 'ratio'
  before: number
  after: number
  target: number | null
  range?: [number, number]
  reachable: boolean | null
  used: boolean
  /** Referans modunda hedefe katılmayan ölçüm: yalnızca bilgi, nedeniyle. */
  excluded?: string
}

interface TargetResult {
  tools: Record<string, number>
  changed: Record<string, { from: number; to: number }>
  metrics: TargetMetricRow[]
  residual: number
  unreachable: string[]
  tools_at_limit: string[]
  warnings: string[]
  elapsed_ms: number
  notice: string
}

interface TargetPanelProps {
  open: TargetMode | null
  apiBase: string
  modelId: string
  regions: NoseRegions | null
  values: Record<string, number>
  canEdit: boolean
  onTabChange: (mode: TargetMode) => void
  onClose: () => void
  onPreview: (values: Record<string, number> | null) => void
  onSetTool: (toolId: string, value: number) => void
  onUndo: () => void
  onApplied: (meta: TargetMeta | null) => void
}

type QueueItem = { type: 'set'; tool: string; value: number } | { type: 'undo' }

const NOTICE_TAIL = 'geometrik bir yaklaşımdır. Tıbbi öneri değildir; kemik, kıkırdak ve '
  + 'cilt yapınız sonucu belirler. Kararı hekiminizle verin.'
const NOTICE: Record<TargetMode, string> = {
  photo: `Bu, fotoğraftaki burun oranlarına ${NOTICE_TAIL}`,
  reference: `Bu, seçilen referans aralıklarına ${NOTICE_TAIL}`,
}
const MINUS = '−'

function formatMetric(value: number | null | undefined, unit: 'deg' | 'ratio'): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  const body = Math.abs(value).toFixed(unit === 'deg' ? 1 : 2).replace('.', ',')
  const sign = value < 0 ? MINUS : ''
  return unit === 'deg' ? `${sign}${body}°` : `${sign}${body}`
}

function formatTool(value: number, unit: NoseTool['unit']): string {
  const body = String(Math.round(Math.abs(value) * 100) / 100).replace('.', ',')
  if (unit === '%') return `%${body}`
  const sign = value === 0 ? '' : value > 0 ? '+' : MINUS
  return unit === 'deg' ? `${sign}${body}°` : `${sign}${body} mm`
}

export default function TargetPanel({
  open, apiBase, modelId, regions, values, canEdit, onTabChange, onClose, onPreview, onSetTool, onUndo, onApplied,
}: TargetPanelProps) {
  const [photos, setPhotos] = useState<Partial<Record<TargetView, File>>>({})
  const [confirming, setConfirming] = useState(false)
  const [consent, setConsent] = useState(false)
  const [strength, setStrength] = useState(0.7)
  const [preset, setPreset] = useState<'female' | 'male'>('female')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<TargetResult | null>(null)
  const [previewing, setPreviewing] = useState(false)
  const [queue, setQueue] = useState<QueueItem[]>([])
  const [appliedSteps, setAppliedSteps] = useState(0)

  // Sıralı uygulama: her render'da bir adım (App güncel toolValues/undoStack ile çalışır)
  useEffect(() => {
    if (queue.length === 0) return
    const [next, ...rest] = queue
    if (next.type === 'set') onSetTool(next.tool, next.value)
    else onUndo()
    setQueue(rest)
  }, [queue, onSetTool, onUndo])

  if (!open) return null
  const mode: TargetMode = open === 'photo' && !PHOTO_ENABLED ? 'reference' : open
  const toolById = new Map((regions?.tools ?? []).map((tool) => [tool.id, tool]))

  function resetResult() {
    setResult(null)
    setError('')
    if (previewing) onPreview(null)
    setPreviewing(false)
  }

  function switchTab(next: TargetMode) {
    resetResult()
    onTabChange(next)
  }

  async function compute() {
    setBusy(true)
    resetResult()
    setConfirming(false)
    setAppliedSteps(0)
    const form = new FormData()
    form.append('model_id', modelId)
    form.append('mode', mode)
    form.append('current_values', JSON.stringify(values))
    if (mode === 'photo') {
      form.append('strength', String(strength))
      form.append('consent', consent ? 'true' : 'false')
      for (const view of TARGET_VIEWS) {
        const file = photos[view.id]
        if (file) form.append(view.id, file)
      }
    } else {
      form.append('preset', preset)
    }
    try {
      const response = await fetch(`${apiBase}/target`, { method: 'POST', body: form })
      const data = await response.json() as TargetResult & { detail?: unknown }
      if (!response.ok) {
        setError(typeof data.detail === 'string' ? data.detail : 'Hedef hesaplanamadı.')
        return
      }
      setResult(data)
    } catch {
      setError('Sunucuya ulaşılamadı. Bağlantıyı kontrol edip tekrar deneyin.')
    } finally {
      setBusy(false)
    }
  }

  function draftValues(): Record<string, number> {
    return { ...values, ...(result?.tools ?? {}) }
  }

  function togglePreview() {
    if (!result) return
    onPreview(previewing ? null : draftValues())
    setPreviewing(!previewing)
  }

  function apply() {
    setConfirming(false)
    if (!result || !canEdit) return
    const steps = Object.entries(result.changed).map(([tool, change]) => ({ type: 'set' as const, tool, value: change.to }))
    if (steps.length === 0) return
    if (previewing) onPreview(null)
    setPreviewing(false)
    setQueue((q) => [...q, ...steps])
    setAppliedSteps(steps.length)
    onApplied({
      mode,
      ...(mode === 'photo' ? { strength } : { preset }),
      metrics_used: result.metrics.filter((m) => m.used).map((m) => m.id),
    })
  }

  function undoApplied() {
    if (appliedSteps < 1) return
    setQueue((q) => [...q, ...Array.from({ length: appliedSteps }, () => ({ type: 'undo' as const }))])
    setAppliedSteps(0)
    onApplied(null)
  }

  function close() {
    if (previewing) onPreview(null)
    setPreviewing(false)
    onClose()
  }

  const changedEntries = Object.entries(result?.changed ?? {})
  const canCompute = mode === 'reference' || (consent && TARGET_VIEWS.every((v) => !v.required || photos[v.id]))

  return (
    <aside className="target-drawer" role="dialog" aria-label="Hedefe benzet">
      <header className="target-head">
        <strong>Hedefe benzet</strong>
        <span className="target-badge target-badge-exp">Deneysel</span>
        <span className="target-badge">Taslak</span>
        <button type="button" className="target-close" onClick={close} aria-label="Kapat">×</button>
      </header>
      <div className="target-tabs" role="tablist">
        <span className="target-tab-wrap" title={PHOTO_ENABLED ? undefined : PHOTO_DISABLED_REASON}>
          <button type="button" role="tab" aria-selected={mode === 'photo'} className={mode === 'photo' ? 'is-active' : ''} disabled={!PHOTO_ENABLED} onClick={() => switchTab('photo')}>Örnek fotoğraf</button>
        </span>
        <button type="button" role="tab" aria-selected={mode === 'reference'} className={mode === 'reference' ? 'is-active' : ''} onClick={() => switchTab('reference')}>Referans aralıkları</button>
      </div>

      <div className="target-body">
        {mode === 'photo' ? (
          <div className="target-form">
            <p className="target-help">Hedef kişinin ön, sağ 45° ve sol 45° fotoğraflarını yükleyin. Sunucuda bu fotoğraflardan geçici bir model oluşturulur, yalnızca burun ölçümleri kullanılır; fotoğraflar ve geçici model saklanmaz.</p>
            {TARGET_VIEWS.map((view) => (
              <label className="target-file" key={view.id}>
                <span>{view.label}</span>
                <input type="file" accept="image/*" aria-label={`Hedef ${view.label}`} onChange={(e) => {
                  const file = e.currentTarget.files?.[0]
                  setPhotos((p) => { const next = { ...p }; if (file) next[view.id] = file; else delete next[view.id]; return next })
                  resetResult()
                }} />
              </label>
            ))}
            <label className="target-check">
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.currentTarget.checked)} />
              Bu fotoğrafı kullanma hakkım var
            </label>
            <label className="target-range">
              <span>Benzetme gücü: <b>%{Math.round(strength * 100)}</b></span>
              <input type="range" min={0} max={1} step={0.1} value={strength} onChange={(e) => setStrength(Number(e.currentTarget.value))} />
            </label>
          </div>
        ) : (
          <div className="target-form">
            <p className="target-help">Literatürdeki referans aralıklarının dışında kalan ölçümleri aralığa en az değişiklikle getiren değerler hesaplanır. Aralıklar hekim onayı bekleyen taslaktır.</p>
            <p className="target-warning">Literatür aralıkları bu modelin ölçümlerine göre kalibre edilmedi.</p>
            <div className="target-segment" role="radiogroup" aria-label="Ön ayar">
              <button type="button" className={preset === 'female' ? 'is-active' : ''} onClick={() => { setPreset('female'); resetResult() }}>Kadın</button>
              <button type="button" className={preset === 'male' ? 'is-active' : ''} onClick={() => { setPreset('male'); resetResult() }}>Erkek</button>
            </div>
          </div>
        )}

        <button type="button" className="target-primary" disabled={busy || !canCompute} onClick={() => void compute()}>
          {busy ? (mode === 'photo' ? 'Hedef model oluşturuluyor…' : 'Hesaplanıyor…') : 'Taslak hesapla'}
        </button>
        {error && <p className="target-error" role="alert">{error}</p>}

        {result && (
          <section className="target-result" aria-label="Sonuç">
            <table className="target-table">
              <thead>
                <tr><th>Ölçüm</th><th>Önce → Sonra</th><th>Hedef</th><th /></tr>
              </thead>
              <tbody>
                {result.metrics.filter((m) => m.used || m.excluded).map((m) => (
                  <tr key={m.id} className={m.excluded ? 'is-info' : undefined} title={m.excluded}>
                    <td>{m.label}</td>
                    <td className="num">{formatMetric(m.before, m.unit)} → {formatMetric(m.after, m.unit)}</td>
                    <td className="num">{m.range ? `${formatMetric(m.range[0], m.unit)}–${formatMetric(m.range[1], m.unit)}` : formatMetric(m.target, m.unit)}</td>
                    <td>{m.excluded ? <span className="target-info-tag">bilgi</span> : m.reachable === null ? '' : m.reachable ? <span className="target-ok">✓</span> : <span className="target-no" title="Araç sınırları içinde ulaşılamadı">✗</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {result.metrics.some((m) => m.excluded) && (
              <p className="target-help">"bilgi" satırları araç değiştirmez; nedenini görmek için satırın üzerine gelin.</p>
            )}
            {changedEntries.length === 0 ? (
              result.metrics.some((m) => m.used) && (
                <p className="target-help">Hiçbir araç değişmiyor{mode === 'reference' ? ': ölçümler zaten referans aralıklarının içinde.' : '.'}</p>
              )
            ) : (
              <ul className="target-changes">
                {changedEntries.map(([id, change]) => {
                  const tool = toolById.get(id)
                  return (
                    <li key={id}>
                      {tool?.label_tr ?? id}: <span className="num">{tool ? formatTool(change.from, tool.unit) : change.from} → {tool ? formatTool(change.to, tool.unit) : change.to}</span>
                      {result.tools_at_limit.includes(id) && <span className="target-limit"> (sınırda)</span>}
                    </li>
                  )
                })}
              </ul>
            )}
            {result.warnings.map((w) => <p key={w} className="target-warning">{w}</p>)}
            <div className="target-actions">
              <button type="button" disabled={changedEntries.length === 0} onClick={togglePreview}>{previewing ? 'Önizlemeyi kapat' : 'Önizle'}</button>
              <button type="button" className="target-primary" disabled={!canEdit || changedEntries.length === 0 || queue.length > 0 || appliedSteps > 0} onClick={() => setConfirming(true)}>Uygula</button>
              <button type="button" onClick={resetResult}>Vazgeç</button>
            </div>
            {confirming && (
              <div className="target-confirm" role="alertdialog" aria-label="Uygulamayı onayla">
                <p>{changedEntries.length} araç değeri modele uygulanacak. Bu deneysel bir taslaktır; tıbbi öneri değildir. Devam edilsin mi?</p>
                <div className="target-actions">
                  <button type="button" className="target-primary" onClick={apply}>Evet, uygula</button>
                  <button type="button" onClick={() => setConfirming(false)}>Vazgeç</button>
                </div>
              </div>
            )}
            {!canEdit && <p className="target-warning">Düzenleme şu anda kullanılamıyor; taslak yalnızca önizlenebilir.</p>}
            {appliedSteps > 0 && (
              <p className="target-applied">
                ✓ {appliedSteps} araç uygulandı.{' '}
                <button type="button" className="target-undo" disabled={queue.length > 0} onClick={undoApplied}>Geri al</button>
              </p>
            )}
          </section>
        )}
        <p className="target-notice">{result?.notice ?? NOTICE[mode]}</p>
      </div>
    </aside>
  )
}
