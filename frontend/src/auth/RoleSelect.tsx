import type { FormEvent } from 'react'
import type { Role } from './role'
import './auth.css'

type RoleSelectProps = {
  onSelect: (role: Role) => void
  onBack: () => void
}

/**
 * Giriş ekranı: hasta ve doktor için ayrı kartlar. Demo sürüm: bilgiler doğrulanmaz, saklanmaz ve
 * sunucuya gönderilmez. Gerçek giriş eklenirse yalnızca onSelect çağrısından önce doğrulama yapılır.
 */
export default function RoleSelect({ onSelect, onBack }: RoleSelectProps) {
  function doctorSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    onSelect('doctor')
  }

  return (
    <div className="auth">
      <header className="auth-bar">
        <button type="button" className="auth-back" onClick={onBack}>
          <span aria-hidden="true">←</span> Ana sayfa
        </button>
        <span className="brand-name">nose3d</span>
      </header>

      <main className="auth-main">
        <div className="auth-intro">
          <span className="auth-kicker">Giriş</span>
          <h1>Nasıl devam etmek istersiniz?</h1>
        </div>

        <div className="auth-cards">
          <section className="auth-card" aria-labelledby="auth-patient-title">
            <span className="auth-role-icon" aria-hidden="true">
              <svg viewBox="0 0 32 32"><circle cx="16" cy="11" r="5" /><path d="M6 27 C7 20 25 20 26 27" /></svg>
            </span>
            <h2 id="auth-patient-title">Hasta girişi</h2>
            <p>Kendi fotoğraflarınızı yükleyin, 3D modelinizde burun değişikliklerini deneyin.</p>
            <ul className="auth-list">
              <li>Ön, sağ 45° ve sol 45° fotoğraf; isterseniz profil ve video</li>
              <li>Öncesi ve sonrası karşılaştırma</li>
              <li>Fotoğraflar yalnızca test amacıyla kullanılır</li>
            </ul>
            <button type="button" className="auth-btn auth-btn-primary" onClick={() => onSelect('patient')}>
              Hasta olarak devam et <span aria-hidden="true">→</span>
            </button>
          </section>

          <section className="auth-card" aria-labelledby="auth-doctor-title">
            <span className="auth-role-icon" aria-hidden="true">
              <svg viewBox="0 0 32 32"><circle cx="16" cy="11" r="5" /><path d="M6 27 C7 20 25 20 26 27" /><path d="M12 21 V25 M10 23 H14" /></svg>
            </span>
            <h2 id="auth-doctor-title">Doktor girişi</h2>
            <p>Hasta modelini düzenleyin, ölçüleri inceleyin, planı PDF olarak dışa aktarın.</p>
            <form className="auth-form" onSubmit={doctorSubmit}>
              <label>
                E-posta
                <input type="email" name="email" autoComplete="off" placeholder="doktor@klinik.com" />
              </label>
              <label>
                Şifre
                <input type="password" name="password" autoComplete="off" placeholder="••••••••" />
              </label>
              <button type="submit" className="auth-btn auth-btn-primary">
                Giriş yap <span aria-hidden="true">→</span>
              </button>
            </form>
            <p className="auth-demo-note">Demo sürüm: giriş bilgileri doğrulanmaz ve kaydedilmez.</p>
          </section>
        </div>
      </main>

      <footer className="auth-footer">Bu araç tıbbi karar yerine geçmez.</footer>
    </div>
  )
}
