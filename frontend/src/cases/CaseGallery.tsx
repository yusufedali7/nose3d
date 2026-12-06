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

/** Doktorun gerçek öncesi/sonrası fotoğrafları yan yana; biri yüklenemezse 3D'ye düşer. */
function CasePhotos({ item, onError }: { item: DemoCase; onError: () => void }) {
  if (!item.photos) return null
  return (
    <div className="case-media case-photos">
      <figure>
        <img src={item.photos.before} alt={`${item.title} — öncesi`} loading="lazy" onError={onError} />
        <span className="case-media-label is-before">Öncesi</span>
      </figure>
      <figure>
        <img src={item.photos.after} alt={`${item.title} — sonrası`} loading="lazy" onError={onError} />
        <span className="case-media-label is-after">Sonrası</span>
      </figure>
    </div>
  )
}

/** Öncelik: fotoğraf → vakanın 3D modeli → ortalama örnek kafa → çizim. */
function CaseMedia({ item }: { item: DemoCase }) {
  const [photoFailed, setPhotoFailed] = useState(false)
  const sketch = <CaseSketch kind={item.sketch} changes={item.changes} />
  if (item.photos && !photoFailed) return <CasePhotos item={item} onError={() => setPhotoFailed(true)} />
  return <CaseModel kind={item.sketch} changes={item.changes} model={item.model} fallback={sketch} />
}

/** Gerçek (onaylı) vaka varsa "Onaylı vakalar", yalnızca yapay kişiler varsa bunu açıkça söyler, yoksa demo. */
function galleryTag(cases: DemoCase[]): string {
  const withMedia = cases.filter((item) => item.photos || item.model)
  if (withMedia.some((item) => !item.synthetic)) return 'Onaylı vakalar'
  if (withMedia.length > 0) return 'Örnek vakalar · yapay zekâ ile üretilmiş kişiler'
  return 'Örnek vakalar · demo'
}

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
  /** Doktor rolünde başlık ve açıklama doktora göre yazılır */
  audience?: 'patient' | 'doctor'
}

export default function CaseGallery({ selectedId, onSelect, audience = 'patient' }: CaseGalleryProps) {
  const [cases, setCases] = useState<DemoCase[]>(DEMO_CASES) // ilk çizim yedek listeyle; JSON gelince değişir
  useEffect(() => {
    let alive = true
    loadCases().then((list) => { if (alive) setCases(list) })
    return () => { alive = false }
  }, [])
  return (
    <section className="case-gallery" id="onceki-vakalar" aria-labelledby="case-gallery-title">
      <header className="case-gallery-head">
        <span className="case-gallery-tag">
          {galleryTag(cases)}
        </span>
        <h2 id="case-gallery-title">{audience === 'doctor' ? 'Örnek vakalar' : 'Doktorunuzun önceki vakaları'}</h2>
        {audience === 'doctor' ? (
          <p>
            Bir vakayı referans seçin; hastanın modeli açılınca tek tuşla ya da asistana
            “Kemer alma vakasını uygula” yazarak modele uygulayabilirsiniz.
          </p>
        ) : (
          <p>
            Beğendiğiniz bir sonucu referans olarak seçin. Kendi modeliniz oluşunca bu değişiklikleri
            modelinizde deneyebilir, doktorunuzla birlikte konuşabilirsiniz.
          </p>
        )}
      </header>
      <div className="case-grid">
        {cases.map((item) => {
          const selected = item.id === selectedId
          return (
            <article key={item.id} className={`case-card${selected ? ' is-selected' : ''}`}>
              <CaseMedia item={item} />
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
        {cases.some((item) => (item.photos || item.model) && item.synthetic)
          ? 'Örnek kişiler yapay zekâ ile üretilmiştir, gerçek kişi değildir; modelleri bu uygulamayla oluşturuldu. '
          : ''}
        {cases.some((item) => (item.photos || item.model) && !item.synthetic)
          ? 'Gerçek vakaların fotoğraf ve 3D modeli, onay vermiş kişilere aittir. '
          : ''}
        Fotoğrafı veya modeli olmayan vakalar ortalama bir örnek kafada, uygulamadaki burun araçlarıyla gösterilir.
        Her yüz farklıdır; aynı sonuç garanti edilmez.
      </p>
    </section>
  )
}

interface ReferenceCardProps {
  item: DemoCase
  canApply: boolean
  /** Referans şu an modelde uygulanmış mı */
  applied: boolean
  onApply: () => void
  onRevert: () => void
  onClear: () => void
}

/** Düzenleme ekranında, hastanın seçtiği referans vaka. */
export function ReferenceCard({ item, canApply, applied, onApply, onRevert, onClear }: ReferenceCardProps) {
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
      {applied ? (
        <button type="button" className="reference-apply reference-revert" onClick={onRevert}>
          Referansı geri çek
        </button>
      ) : (
        <button type="button" className="reference-apply" disabled={!canApply} onClick={onApply}>
          Referansı modelime uygula
        </button>
      )}
    </aside>
  )
}
