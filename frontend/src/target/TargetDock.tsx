/**
 * Kenarda bekleyen hedef kişi: örnek vakalardan modeli olanlar (ör. yapay zekâ ile üretilmiş kişiler) listelenir.
 * Seçilen hedef hatırlanır; "Benzet" (ya da asistana "benzet") burun ölçümlerini hedefe yaklaştırır (POST /target,
 * mode=model). Sonuç tek adımda uygulanır ve "Geri al" ile geri alınır. Tıbbi öneri değildir.
 */
import type { DemoCase } from '../cases/demoCases'

export interface TargetPerson {
  id: string
  title: string
  modelId: string
  synthetic: boolean
}

/** Vakanın 3D modeli /outputs/<model_id>/… ise hedef kişi olabilir. */
export function targetPeople(cases: DemoCase[]): TargetPerson[] {
  const out: TargetPerson[] = []
  for (const item of cases) {
    const match = item.model?.glb_url.match(/\/outputs\/([\w-]+)\//)
    if (match) out.push({ id: item.id, title: item.title, modelId: match[1], synthetic: Boolean(item.synthetic) })
  }
  return out
}

interface TargetDockProps {
  people: TargetPerson[]
  selectedId: string | null
  busy: boolean
  status: string
  canApply: boolean
  onSelect: (id: string | null) => void
  onMatch: () => void
}

export default function TargetDock({ people, selectedId, busy, status, canApply, onSelect, onMatch }: TargetDockProps) {
  if (people.length === 0) return null
  return (
    <aside className="target-dock" aria-label="Hedef kişi">
      <span className="target-dock-tag">Hedef kişi</span>
      <select
        aria-label="Hedef kişi seç"
        value={selectedId ?? ''}
        onChange={(e) => onSelect(e.currentTarget.value || null)}
      >
        <option value="">Seçin…</option>
        {people.map((p) => (
          <option key={p.id} value={p.id}>{p.title}{p.synthetic ? ' (yapay kişi)' : ''}</option>
        ))}
      </select>
      <button type="button" className="target-dock-go" disabled={!selectedId || busy || !canApply} onClick={onMatch}>
        {busy ? 'Benzetiliyor…' : 'Benzet'}
      </button>
      {status && <p className="target-dock-status" role="status">{status}</p>}
      <p className="target-dock-note">Burun ölçümleri hedefe yaklaştırılır; tıbbi öneri değildir.</p>
    </aside>
  )
}
