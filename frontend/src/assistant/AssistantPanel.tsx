import type { Role } from '../auth/role'
import './assistant.css'

type AssistantPanelProps = {
  open: boolean
  role: Role
  onClose: () => void
}

type Message = { from: 'assistant' | 'user'; text: string }

/**
 * Yapay zekâ asistanı — ŞİMDİLİK YALNIZCA TASARIM. Mesaj gönderilmez, hiçbir servise bağlanmaz.
 * Bağlanacağı zaman: SAMPLE_MESSAGES yerine durum (useState) kullanılır, form onSubmit içinde
 * asistan servisine istek atılır ve input/düğmedeki disabled kaldırılır.
 */
const SAMPLE_MESSAGES: Record<Role, Message[]> = {
  patient: [
    { from: 'assistant', text: 'Merhaba! Fotoğraf çekimi, araçlar ya da karşılaştırma ekranı hakkında sorularınızı yanıtlayabilirim.' },
    { from: 'user', text: 'Sağ 45° fotoğrafı nasıl çekmeliyim?' },
    { from: 'assistant', text: 'Başınızı kendi solunuza yaklaşık 45° çevirin; sağ yanağınız kameraya bakmalı.' },
  ],
  doctor: [
    { from: 'assistant', text: 'Merhaba! Ölçümler, burun araçları ve plan çıktısı hakkında yardımcı olabilirim.' },
    { from: 'user', text: 'Burun ucunu 2 mm geri almak profili nasıl etkiler?' },
    { from: 'assistant', text: 'Sağ profil görünümünde “Burun ucu çıkıklığı” aracını −2,0 mm yapıp Perde ile öncesiyle karşılaştırabilirsiniz.' },
  ],
}

const SUGGESTIONS: Record<Role, string[]> = {
  patient: ['Fotoğraf nasıl çekilir?', 'Öncesi / sonrası nasıl görülür?'],
  doctor: ['Ölçüler neyi gösterir?', 'PDF paftada neler var?'],
}

export default function AssistantPanel({ open, role, onClose }: AssistantPanelProps) {
  if (!open) return null

  return (
    <aside className="assistant-panel" role="dialog" aria-label="Asistan">
      <header className="assistant-head">
        <span className="assistant-avatar" aria-hidden="true">
          <svg viewBox="0 0 24 24"><path d="M12 3 L13.8 9.2 L20 11 L13.8 12.8 L12 19 L10.2 12.8 L4 11 L10.2 9.2 Z" /></svg>
        </span>
        <div className="assistant-title">
          <strong>Asistan</strong>
          <span>Yakında · önizleme</span>
        </div>
        <button type="button" className="assistant-close" onClick={onClose} aria-label="Asistanı kapat">×</button>
      </header>

      <div className="assistant-messages">
        {SAMPLE_MESSAGES[role].map((message, index) => (
          <p key={index} className={`assistant-msg from-${message.from}`}>{message.text}</p>
        ))}
        <p className="assistant-preview-note">Bu bir tasarım önizlemesidir; asistan henüz yanıt vermez.</p>
      </div>

      <div className="assistant-suggestions">
        {SUGGESTIONS[role].map((suggestion) => (
          <button key={suggestion} type="button" disabled>{suggestion}</button>
        ))}
      </div>

      <form className="assistant-input" onSubmit={(event) => event.preventDefault()}>
        <input type="text" placeholder="Bir soru yazın…" disabled aria-label="Asistana mesaj" />
        <button type="submit" disabled aria-label="Gönder">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12 H19 M13 6 L19 12 L13 18" /></svg>
        </button>
      </form>
    </aside>
  )
}
