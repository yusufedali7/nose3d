import { useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import './landing.css'
import HeroHead3D from './HeroHead3D'
import { CompareDrawing, DashedArrow, MeasureDrawing, StepEdit, StepModel, StepPhotos } from './drawings'

type LandingPageProps = {
  onStart: () => void
}

const STEPS = [
  { no: '01', title: 'Üç fotoğraf çek', text: 'Önden, sağdan ve soldan 45° açıyla telefonla çekin.', figure: <StepPhotos /> },
  {
    no: '02',
    title: '3D modelin oluşsun',
    text: 'Yüz noktaları bulunur, kafa şablonu yüzüne uyarlanır, ten dokusu fotoğraflarından giydirilir.',
    figure: <StepModel />,
  },
  {
    no: '03',
    title: 'Burnu düzenle, karşılaştır',
    text: 'Kaydırıcılarla milimetre ve derece cinsinden değiştir, öncesiyle yan yana gör.',
    figure: <StepEdit />,
  },
]

const MEASURES = [
  { key: 'A', name: 'Alın–burun açısı', value: '128°', text: 'Alın çizgisi ile burun sırtı arasındaki açı.' },
  { key: 'B', name: 'Burun–dudak açısı', value: '102°', text: 'Burun tabanı ile üst dudak arasındaki açı.' },
  { key: 'C', name: 'Uç çıkıklığı', value: '28,4 mm', text: 'Burun kanadının kökünden burun ucuna yatay uzaklık.' },
  { key: 'D', name: 'Burun uzunluğu', value: '46,2 mm', text: 'Kaş arası çukurdan burun ucuna düz uzaklık.' },
]

const PRIVACY = [
  'Fotoğraflar yalnızca modelinizi oluşturmak için işlenir.',
  'İnternete yüklenmez, üçüncü taraflarla paylaşılmaz.',
  'Model ve değişiklikler istediğiniz an indirilir.',
]

function CompareCurtain() {
  const [position, setPosition] = useState(52)
  const areaRef = useRef<HTMLDivElement>(null)

  function moveTo(clientX: number) {
    const box = areaRef.current?.getBoundingClientRect()
    if (!box) return
    setPosition(Math.min(95, Math.max(5, ((clientX - box.left) / box.width) * 100)))
  }

  function onPointerDown(event: PointerEvent<HTMLDivElement>) {
    event.currentTarget.setPointerCapture(event.pointerId)
    moveTo(event.clientX)
  }

  function onPointerMove(event: PointerEvent<HTMLDivElement>) {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) moveTo(event.clientX)
  }

  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key === 'ArrowLeft') setPosition((value) => Math.max(5, value - 2))
    if (event.key === 'ArrowRight') setPosition((value) => Math.min(95, value + 2))
  }

  return (
    <div className="lp-curtain" ref={areaRef} onPointerDown={onPointerDown} onPointerMove={onPointerMove}>
      <div className="lp-curtain-layer">
        <CompareDrawing variant="before" />
      </div>
      <div className="lp-curtain-layer is-after" style={{ clipPath: `inset(0 0 0 ${position}%)` }}>
        <CompareDrawing variant="after" />
      </div>
      <span className="lp-curtain-label">ÖNCESİ</span>
      <span className="lp-curtain-label is-after">SONRASI</span>
      <div className="lp-curtain-line" style={{ left: `${position}%` }}>
        <button
          type="button"
          className="lp-curtain-handle"
          role="slider"
          aria-label="Öncesi / sonrası perdesi"
          aria-valuemin={5}
          aria-valuemax={95}
          aria-valuenow={Math.round(position)}
          onKeyDown={onKeyDown}
        >
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="M7 5 L2 10 L7 15 M13 5 L18 10 L13 15 M2 10 H18" />
          </svg>
        </button>
      </div>
    </div>
  )
}

export default function LandingPage({ onStart }: LandingPageProps) {
  return (
    <div className="lp">
      <header className="lp-bar">
        <a className="brand lp-logo" href="#top">
          <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
            <path d="M12 4 C12 9 13 12 15 15 C17 18 21 21 21 23 C21 25 18 25 16 24.5 M16 24.5 C16 26 15 27 13 28" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M3 16 H29" stroke="var(--accent)" strokeWidth="1" />
          </svg>
          <span className="brand-name">nose3d</span>
          <span className="brand-caption">3D burun simülasyonu</span>
        </a>
        <nav aria-label="Sayfa bölümleri">
          <a href="#nasil-calisir">Nasıl çalışır</a>
          <a href="#olcumler">Ölçümler</a>
          <a href="#gizlilik">Gizlilik</a>
          <button type="button" className="lp-btn lp-btn-red lp-btn-small" onClick={onStart}>Başla</button>
        </nav>
      </header>

      <main id="top">
        <section className="lp-hero">
          <div className="lp-hero-text">
            <span className="lp-kicker">3D burun simülasyonu</span>
            <h1>Ameliyattan önce, milimetresiyle gör.</h1>
            <p className="lp-lead">
              Telefonla çekilmiş üç fotoğraftan yüzünüzün 3D modelini çıkarır; burnu milimetre ve derece cinsinden
              düzenler, öncesi ve sonrasını yan yana gösterir.
            </p>
            <div className="lp-actions">
              <button type="button" className="lp-btn lp-btn-red" onClick={onStart}>Fotoğraflarını yükle <span aria-hidden="true">→</span></button>
              <a className="lp-btn lp-btn-outline" href="#nasil-calisir">Nasıl çalışır?</a>
            </div>
          </div>
          <figure className="lp-hero-figure">
            <HeroHead3D />
            <figcaption>Örnek model · görsel temsilidir</figcaption>
          </figure>
        </section>

        <section className="lp-section" id="nasil-calisir">
          <header className="lp-section-head">
            <span className="lp-section-no">Nasıl çalışır</span>
            <h2>Üç adım</h2>
          </header>
          <ol className="lp-steps">
            {STEPS.map((step, index) => (
              <li key={step.no} className="lp-step">
                <div className="lp-step-figure">{step.figure}</div>
                <span className="lp-step-no">{step.no}</span>
                <h3>{step.title}</h3>
                <p>{step.text}</p>
                {index < STEPS.length - 1 && <DashedArrow />}
              </li>
            ))}
          </ol>
        </section>

        <section className="lp-section lp-measures" id="olcumler">
          <figure className="lp-measure-figure">
            <MeasureDrawing />
            <figcaption>Şekil 2 · Ölçü noktaları</figcaption>
          </figure>
          <div>
            <header className="lp-section-head">
              <span className="lp-section-no">Ölçümler</span>
              <h2>Her kaydırıcı gerçek bir milimetre.</h2>
            </header>
            <dl className="lp-measure-list">
              {MEASURES.map((measure) => (
                <div key={measure.key}>
                  <dt>
                    <span className="lp-measure-key">{measure.key}</span>
                    {measure.name}
                    <span className="lp-measure-value">{measure.value}</span>
                  </dt>
                  <dd>{measure.text}</dd>
                </div>
              ))}
            </dl>
            <p className="lp-note">Değerler örnektir.</p>
          </div>
        </section>

        <section className="lp-section" aria-labelledby="oncesi-sonrasi">
          <header className="lp-section-head">
            <span className="lp-section-no">Karşılaştırma</span>
            <h2 id="oncesi-sonrasi">Öncesi / Sonrası</h2>
          </header>
          <CompareCurtain />
          <p className="lp-note">Görseller temsilidir.</p>
        </section>

        <section className="lp-section lp-privacy" id="gizlilik">
          <header className="lp-section-head">
            <span className="lp-section-no">Gizlilik</span>
            <h2>Fotoğraflarınız sizde kalır.</h2>
          </header>
          <ul>
            {PRIVACY.map((item, index) => (
              <li key={item}>
                <span className="lp-privacy-no">{String(index + 1).padStart(2, '0')}</span>
                {item}
              </li>
            ))}
          </ul>
        </section>

        <section className="lp-cta">
          <h2>Üç fotoğraf, bir dakikadan kısa.</h2>
          <button type="button" className="lp-btn lp-btn-red lp-btn-large" onClick={onStart}>Başla</button>
        </section>
      </main>

      <footer className="lp-footer">
        <p>Bu araç tıbbi karar yerine geçmez. Sonuçlar bir simülasyondur, cerrahi sonucu garanti etmez.</p>
        <span>nose3d · <span className="lp-mono">2026</span></span>
      </footer>
    </div>
  )
}
