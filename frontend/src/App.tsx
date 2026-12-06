import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import UploadScreen from './upload/UploadScreen'
import type { ReconstructResult } from './upload/types'
import CompareView from './compare/CompareView'
import type { ViewerHandle } from './viewer/Viewer'
import Viewer from './viewer/Viewer'
import ToolPanel from './tools/ToolPanel'
import { displayToolUnit, getDefaultToolValues, NOSE_VIEWS, parseNoseRegions } from './tools/types'
import type { NoseRegions, NoseTool, NoseView } from './tools/types'
import { downloadChanges, downloadEditedGlb, downloadPlanPdf } from './export/exportTools'
import type { ChangeEntry } from './export/exportTools'
import PatientNotice from './auth/PatientNotice'
import { ROLE_LABEL } from './auth/role'
import type { Role } from './auth/role'
import './auth/auth.css'
import ChatPanel from './chat/ChatPanel'
import CaseGallery, { ReferenceCard } from './cases/CaseGallery'
import type { DemoCase } from './cases/demoCases'
import TargetPanel, { PHOTO_ENABLED, TARGET_DISABLED_REASON, TARGET_ENABLED } from './target/TargetPanel'
import TargetDock, { targetPeople } from './target/TargetDock'
import { loadCases } from './cases/demoCases'
import type { TargetMeta, TargetMode } from './target/TargetPanel'
import './workspace.css'

type WorkspaceMode = 'edit' | 'side' | 'wipe'

const FIGURE_TITLES: Record<NoseView, string> = {
  front: 'Ön (0°)',
  right45: 'Sağ çapraz (+45°)',
  right90: 'Sağ profil (+90°)',
  left45: 'Sol çapraz (−45°)',
  left90: 'Sol profil (−90°)',
  bottom: 'Alt görünüm',
}

const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')
const MOCK_MODE = import.meta.env.VITE_USE_MOCK === '1'
const STEP_LABELS: Record<string, string> = {
  check: 'Kontrol',
  landmarks: 'Yüz noktaları',
  fit: 'Model uyumu',
  nose: 'Burun iyileştirme',
  texture: 'Doku',
  export: 'Dışa aktarma',
}

const MOCK_REGIONS: NoseRegions = {
  version: 1,
  units: 'meters',
  vertex_count: 5023,
  landmarks: { pronasale: 0, subnasale: 1, nasion: 2, alare_l: 3, alare_r: 4 },
  tools: [
    { id: 'dorsal_hump', label_tr: 'Burun sırtı kemeri', unit: 'mm', min: -5, max: 4, default: 0, view: 'right90', symmetric: false, vertices: [], weights: [], direction: { type: 'axis', axis: [0, 0, 1] } },
    { id: 'tip_projection', label_tr: 'Burun ucu çıkıklığı', unit: 'mm', min: -5, max: 5, default: 0, view: 'right90', symmetric: false, vertices: [], weights: [], direction: { type: 'axis', axis: [0, 0, 1] } },
    { id: 'tip_rotation', label_tr: 'Burun ucu kalkıklığı', unit: 'deg', min: -25, max: 25, default: 0, view: 'right90', symmetric: false, vertices: [], weights: [], direction: { type: 'rotate' } },
    { id: 'tip_width', label_tr: 'Burun ucu genişliği', unit: 'mm', min: -3.5, max: 2, default: 0, view: 'front', symmetric: true, vertices: [], weights: [], direction: { type: 'radial_x' } },
    { id: 'alar_base_width', label_tr: 'Kanat tabanı genişliği', unit: 'mm', min: -5, max: 4, default: 0, view: 'front', symmetric: true, vertices: [], weights: [], direction: { type: 'radial_x' } },
    { id: 'dorsal_width', label_tr: 'Burun sırtı genişliği', unit: 'mm', min: -1.5, max: 1.5, default: 0, view: 'front', symmetric: true, vertices: [], weights: [], direction: { type: 'radial_x' } },
    { id: 'radix', label_tr: 'Burun kökü', unit: 'mm', min: -4, max: 3.5, default: 0, view: 'right90', symmetric: false, vertices: [], weights: [], direction: { type: 'axis', axis: [0, 1, 0] } },
    { id: 'nose_length', label_tr: 'Burun uzunluğu', unit: 'mm', min: -6, max: 6, default: 0, view: 'right90', symmetric: false, vertices: [], weights: [], direction: { type: 'axis', axis: [0, 0, 1] } },
    { id: 'columella', label_tr: 'Delikler arası köprü', unit: 'mm', min: -4, max: 3.5, default: 0, view: 'bottom', symmetric: false, vertices: [], weights: [], direction: { type: 'axis', axis: [0, 1, 0] } },
    { id: 'alar_flare', label_tr: 'Kanat açıklığı', unit: 'mm', min: -4, max: 4, default: 0, view: 'bottom', symmetric: true, vertices: [], weights: [], direction: { type: 'radial_x' } },
    { id: 'deviation', label_tr: 'Eğrilik düzeltme', unit: '%', min: 0, max: 100, default: 0, view: 'front', symmetric: false, vertices: [], weights: [], direction: { type: 'radial_x' } },
    { id: 'supratip', label_tr: 'Uç üstü çukurluğu', unit: 'mm', min: -4, max: 2.5, default: 0, view: 'right90', symmetric: false, vertices: [], weights: [], direction: { type: 'axis', axis: [0, 0, 1] } },
  ],
}

function resolveApiAsset(path: string): string | null {
  try {
    return new URL(path, `${API_BASE_URL}/`).toString()
  } catch {
    return null
  }
}

function formatNumber(value: number): string {
  return new Intl.NumberFormat('tr-TR').format(value)
}

/** Araç panelindeki biçimle aynı: "−2,0 mm", "+4,0°", "40 %". */
function formatToolValue(tool: NoseTool, value: number): string {
  const body = Math.abs(value).toFixed(tool.unit === '%' ? 0 : 1).replace('.', ',')
  const sign = value < 0 ? '−' : value > 0 ? '+' : ''
  return tool.unit === 'deg' ? `${sign}${body}°` : `${sign}${body} ${displayToolUnit(tool.unit)}`
}

/** İnce çizgi ikonlar (tek renk, currentColor). */
function Icon({ name }: { name: 'undo' | 'reset' | 'download' | 'plus' }) {
  const paths = {
    undo: 'M9 7 L5 11 L9 15 M5 11 H14 A5 5 0 0 1 14 21 H11',
    reset: 'M4 12 A8 8 0 1 0 7 5.8 M4 4 V9 H9',
    download: 'M12 4 V15 M7 10 L12 15 L17 10 M5 19 H19',
    plus: 'M12 5 V19 M5 12 H19',
  }
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d={paths[name]} fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

type AppProps = {
  role: Role
  onSignOut: () => void
}

function App({ role, onSignOut }: AppProps) {
  const [model, setModel] = useState<ReconstructResult | null>(null)
  const [regions, setRegions] = useState<NoseRegions | null>(null)
  const [regionsError, setRegionsError] = useState('')
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>('edit')
  const [view, setView] = useState<NoseView>('front')
  const [toolValues, setToolValues] = useState<Record<string, number>>({})
  const [history, setHistory] = useState<ChangeEntry[]>([])
  const [undoStack, setUndoStack] = useState<Record<string, number>[]>([])
  const [showMeasurements, setShowMeasurements] = useState(false)
  const [showDifference, setShowDifference] = useState(false)
  const [canEdit, setCanEdit] = useState(false)
  const [viewerIssue, setViewerIssue] = useState('')
  const [exportMessage, setExportMessage] = useState('')
  const [regionsLoading, setRegionsLoading] = useState(false)
  const [referenceCase, setReferenceCase] = useState<DemoCase | null>(null)
  const [targetOpen, setTargetOpen] = useState<TargetMode | null>(null)
  // Kenarda bekleyen hedef kişi (örnek vakalardan modeli olanlar); seçim hatırlanır, "benzet" ile uygulanır
  const [caseList, setCaseList] = useState<DemoCase[]>([])
  const [targetPersonId, setTargetPersonId] = useState<string | null>(null)
  const [targetBusy, setTargetBusy] = useState(false)
  const [targetStatus, setTargetStatus] = useState('')
  useEffect(() => {
    let alive = true
    loadCases().then((list) => { if (alive) setCaseList(list) })
    return () => { alive = false }
  }, [])
  const [previewValues, setPreviewValues] = useState<Record<string, number> | null>(null)
  const [targetMeta, setTargetMeta] = useState<TargetMeta | null>(null)
  /** Son uygulanan referans: araçların uygulamadan önceki (before) ve sonraki (after) değerleri. */
  const [referenceApply, setReferenceApply] = useState<{ caseId: string; before: Record<string, number>; after: Record<string, number> } | null>(null)
  const viewerRef = useRef<ViewerHandle | null>(null)
  const workspaceStartedAt = useRef(0)

  const defaultValues = useMemo(() => getDefaultToolValues(regions), [regions])
  const modelUrl = useMemo(
    () => model && !MOCK_MODE ? resolveApiAsset(model.glb_url) : null,
    [model],
  )
  const modelUrlError = model && !MOCK_MODE && !modelUrl
    ? 'Sunucudan geçerli model adresi alınamadı.'
    : ''

  useEffect(() => {
    if (!model || MOCK_MODE) return
    const url = resolveApiAsset(model.nose_regions_url)
    if (!url) return

    const controller = new AbortController()

    fetch(url, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error('Burun bölgeleri sunucudan alınamadı.')
        const parsed = parseNoseRegions(await response.json() as unknown)
        if (!parsed) throw new Error('Burun bölgeleri yanıtı sözleşmeye uymuyor.')
        setRegions(parsed)
        setToolValues(getDefaultToolValues(parsed))
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === 'AbortError') return
        setRegions(null)
        setToolValues({})
        setRegionsError(error instanceof Error ? error.message : 'Burun araçları yüklenemedi.')
      })
      .finally(() => {
        if (!controller.signal.aborted) setRegionsLoading(false)
      })

    return () => controller.abort()
  }, [model])

  const onCapability = useCallback((editable: boolean, issue: string) => {
    setCanEdit(editable)
    setViewerIssue(issue)
  }, [])

  const onModelReady = useCallback((result: ReconstructResult) => {
    setRegionsError('')
    setViewerIssue('')
    setCanEdit(false)
    setWorkspaceMode('edit')
    setView('front')
    setShowMeasurements(false)
    setShowDifference(false)
    setExportMessage('')
    setHistory([])
    setUndoStack([])
    setTargetOpen(null)
    setPreviewValues(null)
    setTargetMeta(null)
    setReferenceApply(null)
    workspaceStartedAt.current = Date.now()
    if (MOCK_MODE) {
      setRegions(MOCK_REGIONS)
      setToolValues(getDefaultToolValues(MOCK_REGIONS))
      setRegionsLoading(false)
    } else {
      setRegions(null)
      setToolValues({})
      setRegionsLoading(Boolean(resolveApiAsset(result.nose_regions_url)))
      if (!resolveApiAsset(result.nose_regions_url)) {
        setRegionsError('Sunucudan geçerli burun bölgeleri adresi alınamadı.')
      }
    }
    setModel(result)
  }, [])

  function addHistory(toolId: string, value: number) {
    setHistory((entries) => [
      ...entries,
      { t: Math.floor((Date.now() - workspaceStartedAt.current) / 1000), tool: toolId, value },
    ])
  }

  function changeTool(tool: NoseTool, value: number) {
    setUndoStack((stack) => [...stack, toolValues])
    setToolValues((current) => ({ ...current, [tool.id]: value }))
    addHistory(tool.id, value)
    setExportMessage('')
  }

  function undoChange() {
    const previous = undoStack[undoStack.length - 1]
    if (!previous) return
    const restored = { ...defaultValues, ...previous }
    const affectedIds = new Set([...Object.keys(toolValues), ...Object.keys(restored)])
    for (const toolId of affectedIds) {
      const value = restored[toolId]
      if (value !== undefined && toolValues[toolId] !== value) addHistory(toolId, value)
    }
    setToolValues(restored)
    setUndoStack((stack) => stack.slice(0, -1))
    setExportMessage('')
  }

  function resetTools() {
    if (Object.keys(toolValues).every((id) => toolValues[id] === defaultValues[id])) return
    setUndoStack((stack) => [...stack, toolValues])
    for (const [id, value] of Object.entries(defaultValues)) {
      if (toolValues[id] !== value) addHistory(id, value)
    }
    setToolValues(defaultValues)
    setExportMessage('')
  }

  /** Hedef kişiye benzet: /target (mode=model) taslağını tek adımda uygular (geri alınabilir). Dönüş: kullanıcı metni. */
  async function matchTargetPerson(personId?: string | null): Promise<string> {
    const people = targetPeople(caseList)
    const id = personId ?? targetPersonId
    const person = people.find((p) => p.id === id)
    if (!person) return 'Önce kenardaki "Hedef kişi" listesinden bir kişi seçin.'
    if (!model || !regions || MOCK_MODE || !canEdit) return 'Benzetme için önce düzenlenebilir bir model açın.'
    setTargetPersonId(person.id)
    setTargetBusy(true)
    setTargetStatus('')
    try {
      const form = new FormData()
      form.append('model_id', model.model_id)
      form.append('mode', 'model')
      form.append('target_model_id', person.modelId)
      form.append('strength', '0.7')
      form.append('current_values', JSON.stringify(toolValues))
      const response = await fetch(`${API_BASE_URL}/target`, { method: 'POST', body: form })
      const data = await response.json() as { changed?: Record<string, { to: number }>; detail?: unknown }
      if (!response.ok) {
        const msg = typeof data.detail === 'string' ? data.detail : 'Benzetme hesaplanamadı.'
        setTargetStatus(msg)
        return msg
      }
      const next = { ...toolValues }
      let count = 0
      for (const tool of regions.tools) {
        const change = data.changed?.[tool.id]
        if (!change) continue
        const value = Math.min(tool.max, Math.max(tool.min, change.to))
        if (next[tool.id] !== value) {
          next[tool.id] = value
          addHistory(tool.id, value)
          count += 1
        }
      }
      if (count === 0) {
        const msg = `“${person.title}” kişisine zaten yakın; bir şey değişmedi.`
        setTargetStatus(msg)
        return msg
      }
      setUndoStack((stack) => [...stack, toolValues])
      setToolValues(next)
      const msg = `“${person.title}” kişisine benzetildi (${count} araç). "Geri al" ile geri alabilirsiniz.`
      setTargetStatus(msg)
      setExportMessage(msg)
      return msg
    } catch {
      const msg = 'Sunucuya ulaşılamadı.'
      setTargetStatus(msg)
      return msg
    } finally {
      setTargetBusy(false)
    }
  }

  /** Seçilen referans vakanın değerlerini modele uygular (araç sınırına kısıtlar; geri alınabilir). */
  function applyReference() {
    if (!referenceCase || !regions) return
    const next = { ...toolValues }
    const before: Record<string, number> = {}
    const after: Record<string, number> = {}
    let clamped = false
    for (const tool of regions.tools) {
      const target = referenceCase.changes[tool.id]
      if (target === undefined) continue
      const value = Math.min(tool.max, Math.max(tool.min, target))
      if (value !== target) clamped = true
      before[tool.id] = toolValues[tool.id] ?? tool.default
      after[tool.id] = value
      if (next[tool.id] !== value) {
        next[tool.id] = value
        addHistory(tool.id, value)
      }
    }
    if (Object.keys(after).length === 0) {
      setExportMessage('Referanstaki araçlar bu modelde bulunamadı.')
      return
    }
    setUndoStack((stack) => [...stack, toolValues])
    setToolValues(next)
    setReferenceApply({ caseId: referenceCase.id, before, after })
    setExportMessage(clamped
      ? `“${referenceCase.title}” uygulandı; bazı değerler bu modelin sınırına göre kısıtlandı.`
      : `“${referenceCase.title}” uygulandı.`)
  }

  /** Referans hâlâ modelde mi? (Geri al / elle değiştirme sonrası kendiliğinden "uygulanmadı" olur.) */
  const referenceApplied = Boolean(
    referenceCase && referenceApply && referenceApply.caseId === referenceCase.id &&
    Object.entries(referenceApply.after).every(([id, value]) => toolValues[id] === value),
  )

  /** Yalnızca referansın değiştirdiği araçları uygulamadan önceki değerlerine döndürür; diğer düzenlemeler kalır. */
  function revertReference() {
    if (!referenceApply || !referenceApplied) return
    const next = { ...toolValues }
    for (const [id, value] of Object.entries(referenceApply.before)) {
      if (next[id] !== value) {
        next[id] = value
        addHistory(id, value)
      }
    }
    setUndoStack((stack) => [...stack, toolValues])
    setToolValues(next)
    setReferenceApply(null)
    setExportMessage('Referans geri çekildi; diğer düzenlemeleriniz korundu.')
  }

  function startNewModel() {
    if (history.length > 0 && !window.confirm('Yeni model açılırsa bu oturumdaki düzenlemeler temizlenecek. Devam edilsin mi?')) return
    setModel(null)
    setRegions(null)
    setToolValues({})
    setHistory([])
    setUndoStack([])
    setTargetOpen(null)
    setPreviewValues(null)
    setTargetMeta(null)
    setReferenceApply(null)
  }

  function exportJson() {
    if (!model) return
    try {
      downloadChanges(model.model_id, regions, toolValues, history, targetMeta)
      setExportMessage('Değişiklik JSON’u indirildi.')
    } catch {
      setExportMessage('Değişiklik JSON’u indirilemedi.')
    }
  }

  async function exportGlb() {
    if (!model) return
    const scene = viewerRef.current?.getScene()
    if (!scene) {
      setExportMessage('GLB dışa aktarmak için model sahnesi henüz hazır değil.')
      return
    }
    try {
      await downloadEditedGlb(scene, model.model_id)
      setExportMessage('Düzenlenmiş GLB indirildi.')
    } catch {
      setExportMessage('Düzenlenmiş GLB dışa aktarılamadı.')
    }
  }

  function exportPdf() {
    if (!model) return
    try {
      const screenshot = viewerRef.current?.capturePng() ?? null
      if (!screenshot) {
        setExportMessage('PDF paftası için 3D görüntüsü henüz hazır değil.')
        return
      }
      downloadPlanPdf(model.model_id, toolValues, regions, screenshot, targetMeta)
      setExportMessage('Simülasyon paftası PDF olarak indirildi.')
    } catch {
      setExportMessage('PDF paftası oluşturulamadı. Görüntüyü yeniden yükleyip tekrar deneyin.')
    }
  }

  const changedTools = (regions?.tools ?? []).filter((tool) => toolValues[tool.id] !== undefined && toolValues[tool.id] !== tool.default)

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
            <path d="M12 4 C12 9 13 12 15 15 C17 18 21 21 21 23 C21 25 18 25 16 24.5 M16 24.5 C16 26 15 27 13 28" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M3 16 H29" stroke="var(--lime)" strokeWidth="1.4" />
          </svg>
          <span className="brand-name">nose3d</span>
          <span className="brand-caption">3D burun simülasyonu</span>
        </div>
        {model && (
          <nav className="workspace-tabs" aria-label="Çalışma görünümü">
            <button type="button" className={workspaceMode === 'edit' ? 'is-active' : ''} onClick={() => setWorkspaceMode('edit')}>Düzenle</button>
            <button type="button" className={workspaceMode === 'side' ? 'is-active' : ''} onClick={() => setWorkspaceMode('side')}>Yan yana</button>
            <button type="button" className={workspaceMode === 'wipe' ? 'is-active' : ''} onClick={() => setWorkspaceMode('wipe')}>Perde</button>
          </nav>
        )}
        <div className="header-actions">
          {model && (
            <>
            <div className="workspace-summary">
              <span className="ready-dot" />
              <span className="model-id">Model hazır · <span className="num">{formatNumber(model.elapsed_ms)} ms</span></span>
              <details>
                <summary>Adımlar</summary>
                <ul>
                  <li>Model: <span className="num">{model.model_id}</span></li>
                  {Object.entries(model.steps_ms).map(([step, duration]) => (
                    <li key={step}>{STEP_LABELS[step] ?? step}: <span className="num">{formatNumber(duration)} ms</span></li>
                  ))}
                </ul>
              </details>
            </div>
            <button type="button" className="new-model-button" onClick={startNewModel}>
              <Icon name="plus" />
              Yeni model
            </button>
            </>
          )}
          <div className="session-actions">
            <span className="role-chip">{ROLE_LABEL[role]}</span>
            <button
              type="button"
              className="session-button"
              onClick={() => {
                if (history.length > 0 && !window.confirm('Çıkış yapılırsa bu oturumdaki düzenlemeler temizlenecek. Devam edilsin mi?')) return
                onSignOut()
              }}
            >
              Çıkış
            </button>
          </div>
        </div>
      </header>

      <main className="app-main">
        {!model ? (
          role === 'patient' ? (
            <div className="upload-with-notice">
              <PatientNotice />
              <UploadScreen onModelReady={onModelReady} />
              <CaseGallery selectedId={referenceCase?.id ?? null} onSelect={setReferenceCase} />
            </div>
          ) : (
            <div className="upload-with-notice">
              <UploadScreen onModelReady={onModelReady} />
              <CaseGallery selectedId={referenceCase?.id ?? null} onSelect={setReferenceCase} audience="doctor" />
            </div>
          )
        ) : (
          <section className={`workspace mode-${previewValues ? 'side' : workspaceMode}${' has-target-launch'}`}>
            {/* Çerçevesiz sahne: model sıcak degrade zeminde, kontroller üstünde yüzer */}
            <div className="workspace-stage">
              {previewValues ? (
                <CompareView
                  modelUrl={modelUrl}
                  placeholder={MOCK_MODE}
                  regions={regions}
                  view={view}
                  defaultValues={toolValues}
                  values={previewValues}
                  mode="side"
                  showMeasurements={showMeasurements}
                  showDifference={showDifference}
                  viewerRef={viewerRef}
                  onCapability={onCapability}
                />
              ) : workspaceMode === 'edit' ? (
                <Viewer
                  ref={viewerRef}
                  modelUrl={modelUrl}
                  placeholder={MOCK_MODE}
                  regions={regions}
                  values={toolValues}
                  view={view}
                  showMeasurements={showMeasurements}
                  showDifference={showDifference}
                  onCapability={onCapability}
                />
              ) : (
                <CompareView
                  modelUrl={modelUrl}
                  placeholder={MOCK_MODE}
                  regions={regions}
                  view={view}
                  defaultValues={defaultValues}
                  values={toolValues}
                  mode={workspaceMode}
                  showMeasurements={showMeasurements}
                  showDifference={showDifference}
                  viewerRef={viewerRef}
                  onCapability={onCapability}
                />
              )}
              {previewValues && <p className="target-preview-banner">Önizleme: hedef taslağı (henüz uygulanmadı)</p>}
              {workspaceMode === 'edit' && !previewValues && (
                <p className="figure-label">
                  <b>Şekil {NOSE_VIEWS.findIndex((preset) => preset.id === view) + 1}</b> — {FIGURE_TITLES[view]}
                </p>
              )}
              {changedTools.length > 0 && (
                <div className="change-chips" aria-label="Yapılan değişiklikler">
                  {changedTools.map((tool) => (
                    <span key={tool.id}>{tool.label_tr} <span className="num">{formatToolValue(tool, toolValues[tool.id])}</span></span>
                  ))}
                </div>
              )}
              <TargetDock
                people={targetPeople(caseList)}
                selectedId={targetPersonId}
                busy={targetBusy}
                status={targetStatus}
                canApply={Boolean(regions) && canEdit && !MOCK_MODE}
                onSelect={(id) => { setTargetPersonId(id); setTargetStatus('') }}
                onMatch={() => { void matchTargetPerson() }}
              />
              {referenceCase && (
                <ReferenceCard
                  item={referenceCase}
                  canApply={Boolean(regions) && canEdit && !MOCK_MODE}
                  applied={referenceApplied}
                  onApply={applyReference}
                  onRevert={revertReference}
                  onClear={() => setReferenceCase(null)}
                />
              )}
              {MOCK_MODE && <span className="mock-preview-note">Mock mod · örnek şekil kullanılıyor</span>}
            </div>

            <div className="stage-toolbar">
              <div className="view-switcher" role="group" aria-label="Model görünümü">
                {NOSE_VIEWS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className={view === preset.id ? 'is-active' : ''}
                    onClick={() => setView(preset.id)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
              <div className="display-options">
                <label>
                  <input type="checkbox" checked={showMeasurements} onChange={(event) => setShowMeasurements(event.currentTarget.checked)} />
                  Ölçüler
                </label>
                {workspaceMode !== 'edit' && (
                  <label>
                    <input type="checkbox" checked={showDifference} onChange={(event) => setShowDifference(event.currentTarget.checked)} />
                    Fark haritası
                  </label>
                )}
              </div>
            </div>

            {/* Yüzen eylem doku: sahnenin altında ortada; telefonda ekranın altına yapışır */}
            <div className="action-dock-row">
              <div className="action-dock" role="toolbar" aria-label="Düzenleme ve dışa aktarma">
                <button type="button" className="dock-button" disabled={undoStack.length === 0} onClick={undoChange} aria-label="Geri al" title="Geri al">
                  <Icon name="undo" />
                  <span className="dock-label-optional">Geri al</span>
                </button>
                <button type="button" className="dock-button" disabled={changedTools.length === 0} onClick={resetTools} aria-label="Sıfırla" title="Sıfırla">
                  <Icon name="reset" />
                  <span className="dock-label-optional">Sıfırla</span>
                </button>
                <span className="dock-divider" aria-hidden="true" />
                <button type="button" className="dock-button" onClick={exportJson} title="Değişiklik JSON’unu indir">
                  <Icon name="download" />
                  <span>JSON</span>
                </button>
                <button type="button" className="dock-button" onClick={() => void exportGlb()} title="Düzenlenmiş GLB modelini indir">
                  <Icon name="download" />
                  <span>GLB</span>
                </button>
                <button type="button" className="dock-button dock-button-primary" onClick={exportPdf}>
                  <span>Pafta PDF</span>
                  <span className="dock-arrow" aria-hidden="true">→</span>
                </button>
              </div>
            </div>

            {/* Sunucu uyarıları (model.warnings) yükleme ekranında gösterildi; burada tekrar listelenmez. */}
            {(exportMessage || regionsError || modelUrlError || regionsLoading || viewerIssue) && (
              <div className="workspace-notices" role="status">
                {regionsLoading && <p>Burun araçları yükleniyor…</p>}
                {regionsError && <p className="notice-warning">{regionsError}</p>}
                {modelUrlError && <p className="notice-warning">{modelUrlError}</p>}
                {viewerIssue && !regionsError && <p className="notice-warning">{viewerIssue}</p>}
                {exportMessage && <p>{exportMessage}</p>}
              </div>
            )}

            {/* Hedefe benzet: DENEYSEL, yalnızca doktor rolü (hasta rolünde düğme yok) */}
            {<span className="target-launch-wrap" title={TARGET_ENABLED ? undefined : TARGET_DISABLED_REASON}>
              <button
                type="button"
                className="target-launch"
                disabled={!TARGET_ENABLED || !regions || regions.tools.length === 0 || MOCK_MODE}
                aria-describedby={TARGET_ENABLED ? undefined : 'target-disabled-reason'}
                onClick={() => setTargetOpen(targetOpen ? null : PHOTO_ENABLED ? 'photo' : 'reference')}
              >
                Hedefe benzet <span className="target-badge target-badge-exp">Deneysel</span>
                <small>{!TARGET_ENABLED ? 'Kapalı' : PHOTO_ENABLED ? 'Örnek fotoğrafa veya referans aralıklarına göre taslak' : 'Referans aralıklarına göre taslak'}</small>
              </button>
              {!TARGET_ENABLED && <span id="target-disabled-reason" className="sr-only">{TARGET_DISABLED_REASON}</span>}
            </span>}
            <ToolPanel
              regions={regions}
              values={toolValues}
              canEdit={canEdit && !MOCK_MODE}
              onChange={changeTool}
              onFocusView={setView}
            />
          </section>
        )}
      </main>
      <footer className="app-footer">Bu araç tıbbi karar yerine geçmez.</footer>
      {model && (
        <TargetPanel
          open={targetOpen}
          apiBase={API_BASE_URL}
          modelId={model.model_id}
          regions={regions}
          values={toolValues}
          canEdit={canEdit && !MOCK_MODE}
          onTabChange={setTargetOpen}
          onClose={() => setTargetOpen(null)}
          onPreview={setPreviewValues}
          onSetTool={(toolId, value) => {
            const tool = regions?.tools.find((t) => t.id === toolId)
            if (tool) changeTool(tool, value)
          }}
          onUndo={undoChange}
          onApplied={setTargetMeta}
        />
      )}
      <ChatPanel
        regions={model ? regions : null}
        values={toolValues}
        modelId={model?.model_id}
        canEdit={Boolean(model && regions) && canEdit && !MOCK_MODE}
        onFocusView={setView}
        onSetTool={(toolId, value) => {
          const tool = regions?.tools.find((t) => t.id === toolId)
          if (tool) changeTool(tool, value)
        }}
        onUndo={undoChange}
        onReset={resetTools}
        onTargetMatch={(caseId) => matchTargetPerson(caseId)}
        onOpenTarget={(mode) => {
          if (!TARGET_ENABLED || (mode === 'photo' && !PHOTO_ENABLED)) return '"Hedefe benzet"in bu modu şu anda kapalı.'
          if (model && regions && !MOCK_MODE) setTargetOpen(mode)
          return null
        }}
      />
    </div>
  )
}

export default App
