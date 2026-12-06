/**
 * Yüzen "Asistana sor" paneli. Chatbot servisine (chatbot/, varsayılan :8001) bağlanır.
 * Sözleşme: contracts/chat_api.md. Sahibi: chatbot ekibi.
 *
 * Model açıkken araç değerlerini (changes.json biçiminde) ve araç tanımlarını (tool_specs) model_context olarak gönderir.
 * Cevaptaki aksiyonlar sırayla uygulanır: set_tool → onSetTool (App.changeTool), undo → onUndo, reset → onReset,
 * focus_tool → onFocusView. Aynı anda değil, her render'da bir tane: App'teki changeTool o anki toolValues'u
 * kapanışta tuttuğu için arka arkaya çağrılırsa geri alma yığını bozulur.
 */
import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import type { NoseRegions, NoseTool, NoseView } from '../tools/types'
import { loadCases, type DemoCase } from '../cases/demoCases'
import './chat.css'

const CHAT_URL = (import.meta.env.VITE_CHAT_URL || 'http://localhost:8001').replace(/\/+$/, '')
const VIEW_IDS: NoseView[] = ['front', 'right45', 'right90', 'left45', 'left90', 'bottom']

interface ChatSource { n: number; id: string; title: string; status?: string }
interface ChatAction {
  type: string
  tool?: string
  view?: string
  mode?: string
  value?: number
  previous?: number
  requested?: number
  clamped?: boolean
}
interface ChatReply {
  answer: string
  sources: ChatSource[]
  flags: Record<string, boolean>
  actions: ChatAction[]
}
interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: ChatSource[]
  urgent?: boolean
  handoff?: boolean
  edits?: string[]
  undoSteps?: number
  undone?: boolean
}

interface ChatPanelProps {
  regions?: NoseRegions | null
  values?: Record<string, number>
  modelId?: string
  canEdit?: boolean
  onFocusView?: (view: NoseView) => void
  onSetTool?: (toolId: string, value: number) => void
  onUndo?: () => void
  onReset?: () => void
  /** Paneli açar ve null döner; açılamıyorsa (hasta rolü, mod kapalı) kullanıcıya gösterilecek metni döner. */
  onOpenTarget?: (mode: 'photo' | 'reference') => string | null
  /** "benzet": seçili (ya da adı geçen) hedef kişiye benzetir; dönen metin sohbete eklenir. */
  onTargetMatch?: (caseId: string | null) => Promise<string>
}

const STARTERS_NO_MODEL = ['Burun estetiği nasıl bir ameliyat?', 'Fotoğrafı nasıl çekmeliyim?', 'Şişlik ne zaman iner?']
const STARTERS_MODEL = [
  'Kemeri 2 mm azalt', 'Burun ucunu 5 derece kaldır', 'Kemer alma vakasını uygula', 'Geri al',
  'Simülasyonda yaptığım değişiklik ne anlama geliyor?', 'Simülasyon gerçek sonucu gösterir mi?',
]
const EDIT_TYPES = new Set(['set_tool', 'undo', 'reset'])
const MINUS = '−'

/** ToolPanel ile aynı adım: mm 0,1 · derece 0,5 · % 1 (sözleşme: tool_specs.step). */
function stepFor(unit: NoseTool['unit']): number {
  if (unit === 'deg') return 0.5
  if (unit === '%') return 1
  return 0.1
}

/** "−2 mm", "+5°", "%50" — Türkçe ondalık virgül, gerçek eksi işareti. */
function formatValue(value: number, unit: NoseTool['unit'], withUnit = true): string {
  const body = String(Math.round(Math.abs(value) * 100) / 100).replace('.', ',')
  if (unit === '%') return withUnit ? `%${body}` : body
  const sign = value === 0 ? '' : value > 0 ? '+' : MINUS
  if (unit === 'deg') return `${sign}${body}°`
  return withUnit ? `${sign}${body} mm` : `${sign}${body}`
}

function newSession() {
  return `web-${Math.random().toString(36).slice(2, 12)}`
}

export default function ChatPanel({
  regions, values, modelId, canEdit = false, onFocusView, onSetTool, onUndo, onReset, onOpenTarget, onTargetMatch,
}: ChatPanelProps) {
  const [open, setOpen] = useState(false)
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [queue, setQueue] = useState<ChatAction[]>([])
  const session = useRef(newSession())
  // Doktorun örnek vakaları: "kemer alma vakasını uygula" gibi komutlar için isim + değer listesi asistana gider
  const [cases, setCases] = useState<DemoCase[]>([])
  useEffect(() => {
    let alive = true
    loadCases().then((list) => { if (alive) setCases(list) })
    return () => { alive = false }
  }, [])
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight })
  }, [messages, open])

  // Aksiyon kuyruğu: her render'da bir aksiyon → App bir sonraki render'da güncel toolValues/undoStack ile çalışır.
  useEffect(() => {
    if (queue.length === 0) return
    const [next, ...rest] = queue
    if (next.type === 'set_tool' && next.tool && typeof next.value === 'number') onSetTool?.(next.tool, next.value)
    else if (next.type === 'undo') onUndo?.()
    else if (next.type === 'reset') onReset?.()
    else if (next.type === 'focus_tool' && next.view && VIEW_IDS.includes(next.view as NoseView)) onFocusView?.(next.view as NoseView)
    setQueue(rest)
  }, [queue, onSetTool, onUndo, onReset, onFocusView])

  function toolOf(id?: string): NoseTool | undefined {
    return regions?.tools.find((tool) => tool.id === id)
  }

  function describeEdit(action: ChatAction): string {
    if (action.type === 'undo') return '✓ Son değişiklik geri alındı'
    if (action.type === 'reset') return '✓ Tüm araçlar sıfırlandı'
    const tool = toolOf(action.tool)
    if (!tool || typeof action.value !== 'number') return '✓ Değişiklik uygulandı'
    const previous = typeof action.previous === 'number' ? formatValue(action.previous, tool.unit, false) : '?'
    return `✓ ${tool.label_tr} ${previous} → ${formatValue(action.value, tool.unit)}${action.clamped ? ' (sınıra göre)' : ''}`
  }

  function undoMessage(index: number, steps: number) {
    if (!canEdit || steps < 1) return
    setQueue((q) => [...q, ...Array.from({ length: steps }, () => ({ type: 'undo' }))])
    setMessages((m) => m.map((msg, i) => (i === index ? { ...msg, undone: true } : msg)))
  }

  function modelContext() {
    if (!regions || !values) return undefined
    const tools: Record<string, number> = {}
    const units: Record<string, string> = {}
    for (const tool of regions.tools) {
      const v = values[tool.id]
      if (v !== undefined && v !== tool.default) {
        tools[tool.id] = v
        units[tool.id] = tool.unit
      }
    }
    // v2: sohbetle düzenleme sınırları istekle gider (backend sınırları koddan okumaz)
    const tool_specs = regions.tools.map((tool) => ({
      id: tool.id,
      label: tool.label_tr,
      unit: tool.unit,
      min: tool.min,
      max: tool.max,
      step: stepFor(tool.unit),
      default: tool.default,
      value: values[tool.id] ?? tool.default,
    }))
    const caseList = cases.map(({ id, title, changes, model }) => ({
      id, title, changes, target_model_id: model?.glb_url.match(/\/outputs\/([\w-]+)\//)?.[1] ?? null,
    }))
    return { model_id: modelId, tools, units, tool_specs, cases: caseList }
  }

  async function ask(text: string) {
    const message = text.trim()
    if (!message || busy) return
    const history = messages.slice(-6).map(({ role, content }) => ({ role, content }))
    setMessages((m) => [...m, { role: 'user', content: message }])
    setInput('')
    setBusy(true)
    try {
      const response = await fetch(`${CHAT_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: session.current, lang: 'tr', message, history, model_context: modelContext() }),
      })
      const data = (await response.json()) as ChatReply
      const actions = data.actions ?? []
      const editActions = actions.filter((a) => EDIT_TYPES.has(a.type))
      const applyEdits = editActions.length > 0 && canEdit
      let content = data.answer
      if (editActions.length > 0 && !canEdit) {
        content += '\n\nBu değişiklik uygulanmadı: düzenleme şu anda kullanılamıyor (model düzenlemeye hazır değil veya örnek modda).'
      }
      // open_target: yalnızca "Hedefe benzet" panelini açar; değerleri hesaplamaz/uygulamaz.
      // Özellik kapalıysa (taslak) panel açılmaz, kullanıcıya bunu söyleriz.
      const targetMatch = actions.find((a) => a.type === 'target_match')
      if (targetMatch && onTargetMatch) {
        void onTargetMatch((targetMatch as { case_id?: string | null }).case_id ?? null).then((text) => {
          setMessages((m) => [...m, { role: 'assistant', content: text }])
        })
      }
      const openTarget = actions.find((a) => a.type === 'open_target')
      if (openTarget && (openTarget.mode === 'photo' || openTarget.mode === 'reference')) {
        const refusal = onOpenTarget
          ? onOpenTarget(openTarget.mode)
          : '"Hedefe benzet" şu anda kullanılamıyor. Belirli bir değişikliği görmek isterseniz "kemeri 2 mm azalt" gibi yazabilirsiniz.'
        if (refusal) content = refusal
      }
      setMessages((m) => [...m, {
        role: 'assistant',
        content,
        sources: data.sources,
        urgent: data.flags?.urgent,
        handoff: data.flags?.handoff_suggested,
        edits: applyEdits ? editActions.map(describeEdit) : undefined,
        undoSteps: applyEdits ? editActions.filter((a) => a.type === 'set_tool' || a.type === 'reset').length : 0,
      }])
      const focus = actions.filter((a) => a.type === 'focus_tool' && a.view).slice(0, 1)
      setQueue((q) => [...q, ...(applyEdits ? editActions : []), ...focus])
    } catch {
      setMessages((m) => [...m, { role: 'assistant', content: 'Asistana şu anda ulaşılamıyor. Biraz sonra tekrar deneyin.' }])
    } finally {
      setBusy(false)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    void ask(input)
  }

  const starters = regions ? STARTERS_MODEL : STARTERS_NO_MODEL
  const lastEditIndex = messages.reduce((last, m, i) => ((m.undoSteps ?? 0) > 0 ? i : last), -1)

  return (
    <>
      {!open && (
        <button type="button" className="chat-launcher" onClick={() => setOpen(true)} aria-label="Asistana sor">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5h16v11H9l-5 4z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /></svg>
          <span>Asistana sor</span>
        </button>
      )}
      {open && (
        <section className="chat-panel" aria-label="nose3d asistanı">
          <header className="chat-head">
            <div>
              <strong>nose3d asistanı</strong>
              <span className="chat-badge">Yapay zekâ</span>
            </div>
            <button type="button" className="chat-close" onClick={() => setOpen(false)} aria-label="Kapat">×</button>
          </header>
          <p className="chat-notice">Bir yapay zekâ ile konuşuyorsunuz. Genel bilgi verir, tıbbi karar yerine geçmez. Kişisel bilgi yazmayın.</p>
          <div className="chat-log" ref={logRef} aria-live="polite">
            {messages.length === 0 && (
              <div className="chat-msg chat-bot">Merhaba! Burun estetiği süreci veya simülasyondaki araçlar hakkında sorabilirsiniz.</div>
            )}
            {messages.map((m, i) => (
              <div key={i} className={`chat-msg ${m.role === 'user' ? 'chat-user' : 'chat-bot'}${m.urgent ? ' chat-urgent' : ''}`}>
                {m.content}
                {m.sources && m.sources.length > 0 && (
                  <details className="chat-sources">
                    <summary>Kaynaklar ({m.sources.length})</summary>
                    <ul>{m.sources.map((s) => <li key={s.id}>[{s.n}] {s.title}</li>)}</ul>
                  </details>
                )}
                {m.handoff && !m.urgent && <span className="chat-handoff">Bu konuyu hekiminizle konuşmanızı öneririz.</span>}
                {m.edits && m.edits.length > 0 && (
                  <div className="chat-edits">
                    {m.edits.map((line, j) => <span key={j} className="chat-edit-line">{line}</span>)}
                    {(m.undoSteps ?? 0) > 0 && i === lastEditIndex && (
                      m.undone
                        ? <span className="chat-edit-undone">Geri alındı</span>
                        : <button type="button" className="chat-edit-undo" onClick={() => undoMessage(i, m.undoSteps ?? 0)}>Geri al</button>
                    )}
                  </div>
                )}
              </div>
            ))}
            {busy && <div className="chat-msg chat-bot chat-typing">Yazıyor…</div>}
          </div>
          {messages.length === 0 && (
            <div className="chat-starters">
              {starters.map((s) => <button key={s} type="button" onClick={() => void ask(s)}>{s}</button>)}
            </div>
          )}
          <form className="chat-form" onSubmit={submit}>
            <input value={input} onChange={(e) => setInput(e.currentTarget.value)} placeholder="Sorunuzu yazın…" maxLength={2000} aria-label="Soru" />
            <button type="submit" disabled={busy || !input.trim()}>Gönder</button>
          </form>
        </section>
      )}
    </>
  )
}
