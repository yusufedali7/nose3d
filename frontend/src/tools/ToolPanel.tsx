import { displayToolUnit, NOSE_VIEWS } from './types'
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

function formatValue(value: number, unit: NoseTool['unit']): string {
  const formatted = new Intl.NumberFormat('tr-TR', {
    maximumFractionDigits: unit === 'mm' ? 1 : 0,
  }).format(value)
  return `${formatted} ${displayToolUnit(unit)}`
}

function ToolControl({
  tool,
  value,
  disabled,
  onChange,
  onFocusView,
}: {
  tool: NoseTool
  value: number
  disabled: boolean
  onChange: (tool: NoseTool, value: number) => void
  onFocusView: (view: NoseTool['view']) => void
}) {
  const noAffectedVertices = tool.vertices.length === 0
  const isDisabled = disabled || noAffectedVertices

  return (
    <div className={`tool-control${isDisabled ? ' is-disabled' : ''}`}>
      <div className="tool-control-heading">
        <label htmlFor={`tool-${tool.id}`}>{tool.label_tr}</label>
        <span className="tool-value">{formatValue(value, tool.unit)}</span>
      </div>
      <input
        id={`tool-${tool.id}`}
        type="range"
        min={tool.min}
        max={tool.max}
        step={stepFor(tool.unit)}
        value={value}
        disabled={isDisabled}
        onChange={(event) => onChange(tool, Number(event.currentTarget.value))}
      />
      <div className="tool-control-footer">
        {noAffectedVertices ? (
          <span>Bu araç için etki alanı sunucudan gelmedi.</span>
        ) : (
          <span>{formatValue(tool.min, tool.unit)} – {formatValue(tool.max, tool.unit)}</span>
        )}
        <button
          type="button"
          className="tool-view-button"
          title={`${VIEW_LABELS[tool.view]} görünümüne geç`}
          onClick={() => onFocusView(tool.view)}
        >
          Görünümü aç · {VIEW_LABELS[tool.view]}
        </button>
      </div>
    </div>
  )
}

export default function ToolPanel({ regions, values, canEdit, onChange, onFocusView }: ToolPanelProps) {
  const tools = regions?.tools ?? []
  const coreTools = CORE_TOOL_IDS.flatMap((id) => tools.filter((tool) => tool.id === id))
  const coreIds = new Set(CORE_TOOL_IDS)
  const extraTools = tools.filter((tool) => !coreIds.has(tool.id))

  if (tools.length === 0) {
    return (
      <aside className="tool-panel">
        <div className="panel-title-row">
          <div>
            <span className="eyebrow">DÜZENLEME</span>
            <h2>Burun araçları</h2>
          </div>
        </div>
        <p className="panel-empty">
          Bu model için burun araçları henüz hazır değil. Model yine de görüntülenebilir ve dışa aktarılabilir.
        </p>
      </aside>
    )
  }

  return (
    <aside className="tool-panel">
      <div className="panel-title-row">
        <div>
          <span className="eyebrow">DÜZENLEME</span>
          <h2>Burun araçları</h2>
        </div>
        <span className="tool-count">{tools.length} araç</span>
      </div>
      {!canEdit && (
        <p className="panel-notice">
          Model görüntülenebilir; düzenleme için FLAME vertex sırası doğrulanamadı.
        </p>
      )}
      <div className="tool-group">
        <h3>Temel araçlar</h3>
        {coreTools.length === 0 ? (
          <p className="panel-muted">Temel araç tanımı bulunamadı.</p>
        ) : (
          coreTools.map((tool) => (
            <ToolControl
              key={tool.id}
              tool={tool}
              value={values[tool.id] ?? tool.default}
              disabled={!canEdit}
              onChange={onChange}
              onFocusView={onFocusView}
            />
          ))
        )}
      </div>
      {extraTools.length > 0 && (
        <details className="extra-tools" open>
          <summary>Ek araçlar <span>{extraTools.length}</span></summary>
          <div className="tool-group">
            {extraTools.map((tool) => (
              <ToolControl
                key={tool.id}
                tool={tool}
                value={values[tool.id] ?? tool.default}
                disabled={!canEdit}
                onChange={onChange}
                onFocusView={onFocusView}
              />
            ))}
          </div>
        </details>
      )}
    </aside>
  )
}
