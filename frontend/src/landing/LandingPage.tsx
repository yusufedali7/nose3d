import './landing.css'
import HeroHead3D from './HeroHead3D'

type LandingPageProps = {
  onStart: () => void
}

const STEPS = [
  { no: '01', title: 'Fotoğraflarını çek', text: 'Önden ve iki yandan 45°; istersen profil ve video.' },
  { no: '02', title: '3D modelin oluşsun', text: 'Yüzüne uyarlanmış, dokulu kafa.' },
  { no: '03', title: 'Burnu düzenle', text: 'Milimetreyle değiştir, öncesiyle karşılaştır.' },
]

export default function LandingPage({ onStart }: LandingPageProps) {
  return (
    <div className="lp">
      <header className="lp-bar">
        <a className="brand lp-logo" href="#top">
          <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
            <path d="M12 4 C12 9 13 12 15 15 C17 18 21 21 21 23 C21 25 18 25 16 24.5 M16 24.5 C16 26 15 27 13 28" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M3 16 H29" stroke="var(--lime)" strokeWidth="1.4" />
          </svg>
          <span className="brand-name">nose3d</span>
          <span className="brand-caption">3D burun simülasyonu</span>
        </a>
        <button type="button" className="lp-btn lp-btn-red lp-btn-small" onClick={onStart}>Başla</button>
      </header>

      <main id="top">
        <section className="lp-hero">
          <div className="lp-hero-text">
            <span className="lp-kicker">3D burun simülasyonu</span>
            <h1>Ameliyattan önce, milimetresiyle gör.</h1>
            <p className="lp-lead">Fotoğraflarınızdan yüzünüzün 3D modeli; burnu düzenleyin, öncesi ve sonrasını görün.</p>
            <div className="lp-actions">
              <button type="button" className="lp-btn lp-btn-red" onClick={onStart}>
                Fotoğraflarını yükle <span aria-hidden="true">→</span>
              </button>
            </div>
            <ol className="lp-steps">
              {STEPS.map((step) => (
                <li key={step.no}>
                  <span className="lp-step-no">{step.no}</span>
                  <strong>{step.title}</strong>
                  <span>{step.text}</span>
                </li>
              ))}
            </ol>
          </div>
          <figure className="lp-hero-figure">
            <HeroHead3D />
            <figcaption>Örnek model · görsel temsilidir</figcaption>
          </figure>
        </section>
      </main>

      <footer className="lp-footer">
        <p>Bu araç tıbbi karar yerine geçmez. Sonuçlar bir simülasyondur, cerrahi sonucu garanti etmez.</p>
        <span>nose3d · <span className="lp-mono">2026</span></span>
      </footer>
    </div>
  )
}
