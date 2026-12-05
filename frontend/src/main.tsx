import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import LandingPage from './landing/LandingPage.tsx'

// Ana sayfa varsayılan; "#/uygulama" yükleme ve düzenleme ekranlarını açar. Bölüm bağlantıları (#gizlilik vb.)
// ana sayfada kalır, tarayıcının geri düğmesi ana sayfaya döner.
const APP_HASH = '#/uygulama'

function Root() {
  const [hash, setHash] = useState(() => window.location.hash)

  useEffect(() => {
    const onHashChange = () => setHash(window.location.hash)
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  if (hash === APP_HASH) return <App />
  return (
    <LandingPage
      onStart={() => {
        window.location.hash = APP_HASH
        window.scrollTo(0, 0)
      }}
    />
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Root />
  </StrictMode>,
)
