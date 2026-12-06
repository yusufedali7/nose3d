/**
 * Hasta yükleme ekranının altında: doktorun önceki vakaları (public/cases.json; okunamazsa koddaki yedek liste).
 * Hasta bir vakayı referans seçer; kendi modeli açılınca ReferenceCard ile modeline uygulayabilir.
 */
import { useEffect, useState } from 'react'
import CaseSketch from './CaseSketch'
import CaseModel from './CaseModel'
import { DEMO_CASES, TOOL_INFO, formatCaseValue, loadCases } from './demoCases'
import type { DemoCase } from './demoCases'
import './cases.css'

function ChangeList({ changes }: { changes: Record<string, number> }) {
  return (
    <ul className="case-changes">
      {Object.entries(changes).map(([id, value]) => (
        <li key={id}>
          <span>{TOOL_INFO[id]?.label ?? id}</span>
          <span className="num">{formatCaseValue(id, value)}</span>
        </li>
      ))}
    </ul>
  )
}

interface CaseGalleryProps {
  selectedId: string | null
  onSelect: (item: DemoCase | null) => void
}

export default function CaseGallery({ selectedId, onSelect }: CaseGalleryProps) {
  const [cases, setCases] = useState<DemoCase[]>(DEMO_CASES) // ilk çizim yedek listeyle; JSON gelince değişir
  useEffect(() => {
    let alive = true
    loadCases().then((list) => { if (alive) setCases(list) })
    return () => { alive = false }
  }, [])
  return (
    <section className="case-gallery" id="onceki-vakalar" aria-labelledby="case-gallery-title">
      <header className="case-gallery-head">
        <span className="case-gallery-tag">Örnek vakalar · demo</span>
        <h2 id="case-gallery-title">Doktorunuzun önceki vakaları</h2>
        <p>
          Beğendiğiniz bir sonucu referans olarak seçin. Kendi modeliniz oluşunca bu değişiklikleri
          modelinizde deneyebilir, doktorunuzla birlikte konuşabilirsiniz.
        </p>
      </header>
      <div className="case-grid">
        {cases.map((item) => {
          const selected = item.id === selectedId
          return (
            <article key={item.id} className={`case-card${selected ? ' is-selected' : ''}`}>
              <CaseModel kind={item.sketch} changes={item.changes} fallback={<CaseSketch kind={item.sketch} changes={item.changes} />} />
              <div className="case-body">
                <h3>{item.title}</h3>
                <p>{item.summary}</p>
                <ChangeList changes={item.changes} />
              </div>
              <button
                type="button"
                className={`case-select${selected ? ' is-selected' : ''}`}
                aria-pressed={selected}
                onClick={() => onSelect(selected ? null : item)}
              >
                {selected ? 'Referans seçildi ✓' : 'Referans olarak seç'}
              </button>
            </article>
          )
        })}
      </div>
      <p className="case-legend">
        Örnekler ortalama bir yüz modelinde, uygulamadaki burun araçlarıyla gösterilir; gerçek hasta görüntüsü içermez.
        Her yüz farklıdır; aynı sonuç garanti edilmez.
      </p>
    </section>
  )
}

interface ReferenceCardProps {
  item: DemoCase
  canApply: boolean
  onApply: () => void
  onClear: () => void
}

/** Düzenleme ekranında, hastanın seçtiği referans vaka. */
export function ReferenceCard({ item, canApply, onApply, onClear }: ReferenceCardProps) {
  return (
    <aside className="reference-card" aria-label="Seçilen referans vaka">
      <div className="reference-head">
        <span className="reference-tag">Referans vaka</span>
        <button type="button" className="reference-clear" onClick={onClear} aria-label="Referansı kaldır" title="Referansı kaldır">×</button>
      </div>
      <div className="reference-main">
        <CaseSketch kind={item.sketch} changes={item.changes} />
        <div>
          <strong>{item.title}</strong>
          <ChangeList changes={item.changes} />
        </div>
      </div>
      <button type="button" className="reference-apply" disabled={!canApply} onClick={onApply}>
        Referansı modelime uygula
      </button>
    </aside>
  )
}
