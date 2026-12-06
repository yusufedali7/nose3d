/**
 * Yüzen "Asistana sor" paneli. Chatbot servisine (chatbot/, varsayılan :8001) bağlanır.
 * Sözleşme: contracts/chat_api.md. Sahibi: chatbot ekibi.
 *
 * Model açıkken araç değerlerini (changes.json biçiminde) model_context olarak gönderir;
 * cevaptaki focus_tool aksiyonu kamerayı ilgili görünüme çevirir.
 */
import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import type { NoseRegions, NoseView } from '../tools/types'
import './chat.css'

const CHAT_URL = (import.meta.env.VITE_CHAT_URL || 'http://localhost:8001').replace(/\/+$/, '')
const VIEW_IDS: NoseView[] = ['front', 'right45', 'right90', 'left45', 'left90', 'bottom']

interface ChatSource { n: number; id: string; title: string; status?: string }
interface ChatAction { type: string; tool?: string; view?: string }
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
}

interface ChatPanelProps {
  regions?: NoseRegions | null
  values?: Record<string, number>
  modelId?: string
  onFocusView?: (view: NoseView) => void
}

const STARTERS_NO_MODEL = ['Burun estetiği nasıl bir ameliyat?', 'Fotoğrafı nasıl çekmeliyim?', 'Şişlik ne zaman iner?']
const STARTERS_MODEL = ['Simülasyonda yaptığım değişiklik ne anlama geliyor?', 'Simülasyon gerçek sonucu gösterir mi?', 'Şişlik ne zaman iner?']

function newSession() {
  return `web-${Math.random().toString(36).slice(2, 12)}`
}

export default function ChatPanel({ regions, values, modelId, onFocusView }: ChatPanelProps) {
  const [open, setOpen] = useState(false)
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const session = useRef(newSession())
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight })
  }, [messages, open])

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
    return { model_id: modelId, tools, units }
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
      setMessages((m) => [...m, {
        role: 'assistant',
        content: data.answer,
        sources: data.sources,
        urgent: data.flags?.urgent,
        handoff: data.flags?.handoff_suggested,
      }])
      const focus = data.actions?.find((a) => a.type === 'focus_tool' && a.view)
      if (focus?.view && onFocusView && VIEW_IDS.includes(focus.view as NoseView)) onFocusView(focus.view as NoseView)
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
