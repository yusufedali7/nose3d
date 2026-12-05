import Viewer from './viewer/Viewer'

export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        <h1>nose3d</h1>
        <span>Fotoğraftan 3D burun simülasyonu</span>
      </header>
      <main className="app-main">
        <Viewer />
      </main>
      <footer className="app-footer">Bu araç tıbbi karar yerine geçmez.</footer>
    </div>
  )
}
