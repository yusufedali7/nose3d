import { useState } from 'react'
import { NOSE_VIEWS } from './types'
import type { NoseRegions, NoseTool } from './types'
import './tools.css'

interface ToolPanelProps {
  regions: NoseRegions | null
  values: Record<string, number>
  canEdit: boolean
  onChange: (tool: NoseTool, value: number) => void
  onFocusView: (view: NoseTool['view']) => void
}

const CORE_TOOL_IDS = [
  'dorsal_hump',
  'tip_projection',
  'tip_rotation',
  'tip_width',
  'alar_base_width',
  'dorsal_width',
]
const VIEW_LABELS = Object.fromEntries(NOSE_VIEWS.map(({ id, label }) => [id, label]))

function stepFor(unit: NoseTool['unit']): number {
  if (unit === 'deg') return 0.5
  if (unit === '%') return 1
  return 0.1
}

const MINUS = '−'

/** "−2,0 mm", "+5,0°", "40 %" — Türkçe ondalık virgül, gerçek eksi işareti. */
function formatValue(value: number, unit: NoseTool['unit']): string {
  const digits = unit === '%' ? 0 : 1
  const body = Math.abs(value).toFixed(digits).replace('.', ',')
  const sign = value < 0 && Number(body.replace(',', '.')) !== 0 ? MINUS : value > 0 ? '+' : ''
  if (unit === 'deg') return `${sign}${body}°`
  return `${sign}${body} ${unit}`
}

function formatTick(value: number): string {
  return value < 0 ? `${MINUS}${Math.abs(value)}` : String(value)
}

/** Cetvel: her birimde kısa çentik, her 5 birimde uzun çentik ve rakam, sıfırda kırmızı işaret. */
function Ruler({ min, max }: { min: number; max: number }) {
  const span = max - min
  if (!(span > 0)) return null
  const minor = span <= 40 ? 1 : 5
  const major = minor * 5
  const position = (value: number) => `calc(7px + (100% - 14px) * ${(value - min) / span})`
  const ticks: number[] = []
  for (let value = Math.ceil(min / minor) * minor; value <= max + 1e-9; value += minor) ticks.push(Number(value.toFixed(6)))
  const isMajor = (value: number) => Math.abs(value / major - Math.round(value / major)) < 1e-6
  const labels = ticks.filter(isMajor)
  // Cetvelin uçları da okunur olsun: yakınında rakam yoksa uç değeri soluk yaz.
  const ends = [min, max].filter((end) => labels.every((label) => Math.abs(label - end) > minor * 1.5))
  return (
    <div className="ruler" aria-hidden="true">
      {ticks.map((value) => (
        <span key={value} className={`ruler-tick${isMajor(value) ? ' is-major' : ''}`} style={{ left: position(value) }} />
      ))}
      {labels.map((value) => (
        <span key={`l${value}`} className="ruler-label" style={{ left: position(value) }}>{formatTick(value)}</span>
      ))}
      {ends.map((value) => (
        <span key={`e${value}`} className="ruler-label is-end" style={{ left: position(value) }}>{formatTick(value)}</span>
      ))}
      {min <= 0 && max >= 0 && <span className="ruler-zero" style={{ left: position(0) }} />}
    </div>
  )
}

function ToolControl({
  tool,
  number,
  value,
  disabled,
  selected,
  onSelect,
  onChange,
  onFocusView,
}: {
  tool: NoseTool
  number: number
  value: number
  disabled: boolean
  selected: boolean
  onSelect: (tool: NoseTool) => void
  onChange: (tool: NoseTool, value: number) => void
  onFocusView: (view: NoseTool['view']) => void
}) {
  const noAffectedVertices = tool.vertices.length === 0
  const isDisabled = disabled || noAffectedVertices
  const changed = value !== tool.default

  return (
    <div className={`tool-control${isDisabled ? ' is-disabled' : ''}${selected ? ' is-selected' : ''}`}>
      <div className="tool-control-heading">
        <label htmlFor={`tool-${tool.id}`}>
          <span className="tool-number">{String(number).padStart(2, '0')}</span>
          {tool.label_tr}
        </label>
        <span className={`tool-value${changed ? ' is-changed' : ''}`}>{formatValue(value, tool.unit)}</span>
      </div>
      <div className="ruler-slider">
        <input
          id={`tool-${tool.id}`}
          type="range"
          min={tool.min}
          max={tool.max}
          step={stepFor(tool.unit)}
          value={value}
          disabled={isDisabled}
          onFocus={() => onSelect(tool)}
          onPointerDown={() => onSelect(tool)}
          onChange={(event) => onChange(tool, Number(event.currentTarget.value))}
        />
        <Ruler min={tool.min} max={tool.max} />
      </div>
      <div className="tool-control-footer">
        {noAffectedVertices ? <span>Bu araç için etki alanı sunucudan gelmedi.</span> : <span />}
        <button
          type="button"
          className="tool-view-button"
          title={`${VIEW_LABELS[tool.view]} görünümüne geç`}
          onClick={() => {
            onSelect(tool)
            onFocusView(tool.view)
          }}
        >
          Görünüm · {VIEW_LABELS[tool.view]}
        </button>
      </div>
    </div>
  )
}

export default function ToolPanel({ regions, values, canEdit, onChange, onFocusView }: ToolPanelProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const tools = regions?.tools ?? []
  const coreTools = CORE_TOOL_IDS.flatMap((id) => tools.filter((tool) => tool.id === id))
  const coreIds = new Set(CORE_TOOL_IDS)
  const extraTools = tools.filter((tool) => !coreIds.has(tool.id))
  const numbers = new Map([...coreTools, ...extraTools].map((tool, index) => [tool.id, index + 1]))

  const heading = (
    <div className="panel-title-row">
      <div>
        <span className="eyebrow">DÜZENLEME</span>
        <h2>Burun Araçları</h2>
      </div>
      {tools.length > 0 && <span className="tool-count">{tools.length} araç</span>}
    </div>
  )

  if (tools.length === 0) {
    return (
      <aside className="tool-panel">
        {heading}
        <p className="panel-empty">
          Bu model için burun araçları henüz hazır değil. Model yine de görüntülenebilir ve dışa aktarılabilir.
        </p>
      </aside>
    )
  }

  const renderTool = (tool: NoseTool) => (
    <ToolControl
      key={tool.id}
      tool={tool}
      number={numbers.get(tool.id) ?? 0}
      value={values[tool.id] ?? tool.default}
      disabled={!canEdit}
      selected={selectedId === tool.id}
      onSelect={(next) => setSelectedId(next.id)}
      onChange={onChange}
      onFocusView={onFocusView}
    />
  )

  return (
    <aside className="tool-panel">
      {heading}
      {!canEdit && (
        <p className="panel-notice">
          Model görüntülenebilir; düzenleme için FLAME vertex sırası doğrulanamadı.
        </p>
      )}
      <div className="tool-group">
        <h3>Temel araçlar</h3>
        {coreTools.length === 0 ? <p className="panel-muted">Temel araç tanımı bulunamadı.</p> : coreTools.map(renderTool)}
      </div>
      {extraTools.length > 0 && (
        <details className="extra-tools" open>
          <summary>Ek araçlar <span>{extraTools.length}</span></summary>
          <div className="tool-group">{extraTools.map(renderTool)}</div>
        </details>
      )}
    </aside>
  )
}
