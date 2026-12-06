import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import LandingPage from './landing/LandingPage.tsx'
import RoleSelect from './auth/RoleSelect.tsx'
import { LOGIN_HASH, ROLE_HASH } from './auth/role.ts'
import type { Role } from './auth/role.ts'

// Ana sayfa varsayılan. "#/giris" hasta/doktor seçimi; "#/hasta" ve "#/doktor" uygulamayı o rolle açar.
// "#/uygulama" eski bağlantılar için doktor görünümüdür. Tarayıcının geri düğmesi bir önceki ekrana döner.
const LEGACY_APP_HASH = '#/uygulama'

function go(hash: string) {
  window.location.hash = hash
  window.scrollTo(0, 0)
}

function roleFromHash(hash: string): Role | null {
  if (hash === ROLE_HASH.patient) return 'patient'
  if (hash === ROLE_HASH.doctor || hash === LEGACY_APP_HASH) return 'doctor'
  return null
}

function Root() {
  const [hash, setHash] = useState(() => window.location.hash)

  useEffect(() => {
    const onHashChange = () => setHash(window.location.hash)
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  const role = roleFromHash(hash)
  // key: rol değişince uygulama durumu sıfırlanır (bir rolün modeli diğerinde görünmez)
  if (role) return <App key={role} role={role} onSignOut={() => go(LOGIN_HASH)} />
  if (hash === LOGIN_HASH) return <RoleSelect onSelect={(next) => go(ROLE_HASH[next])} onBack={() => go('')} />
  return <LandingPage onStart={() => go(LOGIN_HASH)} />
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Root />
  </StrictMode>,
)
