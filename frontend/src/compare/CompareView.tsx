import { useCallback, useRef, useState } from 'react'
import type { KeyboardEvent, PointerEvent, RefObject } from 'react'
import Viewer from '../viewer/Viewer'
import type { ViewerHandle } from '../viewer/Viewer'
import type { DimensionValues } from '../viewer/DimensionOverlay'
import type { NoseRegions, NoseView } from '../tools/types'
import './compare.css'

interface CompareViewProps {
  modelUrl: string | null
  placeholder: boolean
  regions: NoseRegions | null
  view: NoseView
  defaultValues: Record<string, number>
  values: Record<string, number>
  mode: 'side' | 'wipe'
  showMeasurements: boolean
  showDifference: boolean
  viewerRef: RefObject<ViewerHandle | null>
  onCapability: (canEdit: boolean, issue: string) => void
}

const EMPTY_MEASUREMENTS: DimensionValues = { lengthMm: null, tipAngleDeg: null, widthMm: null }
const MINUS = '−'

type Row = { key: keyof DimensionValues; label: string; unit: 'mm' | 'deg' }
const ROWS: Row[] = [
  { key: 'lengthMm', label: 'Burun uzunluğu', unit: 'mm' },
  { key: 'tipAngleDeg', label: 'Burun ucu açısı', unit: 'deg' },
  { key: 'widthMm', label: 'Kanat genişliği', unit: 'mm' },
]

function formatMeasure(value: number, unit: Row['unit'], signed = false): string {
  const digits = unit === 'mm' ? 1 : 0
  const body = Math.abs(value).toFixed(digits).replace('.', ',')
  const sign = value < 0 ? MINUS : signed ? '+' : ''
  return unit === 'mm' ? `${sign}${body} mm` : `${sign}${body}°`
}

/** Fark, tabloda GÖSTERİLEN (yuvarlanmış) değerlerden hesaplanır; böylece satırlar kendi içinde tutarlıdır. */
function visibleDifference(after: number | null, before: number | null, unit: Row['unit']): number | null {
  if (after === null || before === null) return null
  const step = unit === 'mm' ? 0.1 : 1
  const steps = Math.round(after / step) - Math.round(before / step)
  return steps === 0 ? null : steps * step
}

function MeasureTable({ values, baseline }: { values: DimensionValues; baseline?: DimensionValues }) {
  return (
    <table className="measure-table">
      <tbody>
        {ROWS.map((row) => {
          const value = values[row.key]
          const diff = baseline ? visibleDifference(value, baseline[row.key], row.unit) : null
          return (
            <tr key={row.key}>
              <th scope="row">{row.label}</th>
              <td className="num">{value === null ? '—' : formatMeasure(value, row.unit)}</td>
              <td className="num measure-diff">{diff === null ? '' : formatMeasure(diff, row.unit, true)}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

export default function CompareView({
  modelUrl,
  placeholder,
  regions,
  view,
  defaultValues,
  values,
  mode,
  showMeasurements,
  showDifference,
  viewerRef,
  onCapability,
}: CompareViewProps) {
  const [wipePosition, setWipePosition] = useState(50)
  const [beforeMeasures, setBeforeMeasures] = useState<DimensionValues>(EMPTY_MEASUREMENTS)
  const [afterMeasures, setAfterMeasures] = useState<DimensionValues>(EMPTY_MEASUREMENTS)
  const wipeRef = useRef<HTMLDivElement | null>(null)
  const dragging = useRef(false)

  const moveTo = useCallback((clientX: number) => {
    const box = wipeRef.current?.getBoundingClientRect()
    if (!box || box.width === 0) return
    setWipePosition(Math.min(95, Math.max(5, ((clientX - box.left) / box.width) * 100)))
  }, [])

  function startDrag(event: PointerEvent<HTMLButtonElement>) {
    dragging.current = true
    event.currentTarget.setPointerCapture(event.pointerId)
    moveTo(event.clientX)
  }

  function drag(event: PointerEvent<HTMLButtonElement>) {
    if (dragging.current) moveTo(event.clientX)
  }

  function stopDrag(event: PointerEvent<HTMLButtonElement>) {
    dragging.current = false
    event.currentTarget.releasePointerCapture(event.pointerId)
  }

  function nudge(event: KeyboardEvent<HTMLButtonElement>) {
    const step = event.shiftKey ? 10 : 2
    const next = event.key === 'ArrowLeft' ? wipePosition - step
      : event.key === 'ArrowRight' ? wipePosition + step
        : event.key === 'Home' ? 5
          : event.key === 'End' ? 95
            : null
    if (next === null) return
    event.preventDefault()
    setWipePosition(Math.min(95, Math.max(5, next)))
  }

  const before = (
    <Viewer
      modelUrl={modelUrl}
      placeholder={placeholder}
      regions={regions}
      values={defaultValues}
      view={view}
      controlsEnabled={false}
      showMeasurements={showMeasurements}
      onMeasurements={setBeforeMeasures}
    />
  )
  const after = (
    <Viewer
      ref={viewerRef}
      modelUrl={modelUrl}
      placeholder={placeholder}
      regions={regions}
      values={values}
      view={view}
      controlsEnabled={false}
      showMeasurements={showMeasurements}
      showDifference={showDifference}
      onCapability={onCapability}
      onMeasurements={setAfterMeasures}
    />
  )

  if (mode === 'wipe') {
    return (
      <div className="compare-wipe" ref={wipeRef}>
        <div className="compare-layer compare-layer-before">{before}</div>
        <div className="compare-layer compare-layer-after" style={{ clipPath: `inset(0 0 0 ${wipePosition}%)` }}>
          {after}
        </div>
        <div className="wipe-line" style={{ left: `${wipePosition}%` }}>
          <button
            type="button"
            className="wipe-handle"
            role="slider"
            aria-label="Öncesi / Sonrası perde çizgisi"
            aria-valuemin={5}
            aria-valuemax={95}
            aria-valuenow={Math.round(wipePosition)}
            onPointerDown={startDrag}
            onPointerMove={drag}
            onPointerUp={stopDrag}
            onPointerCancel={stopDrag}
            onKeyDown={nudge}
          >
            <svg viewBox="0 0 20 20" aria-hidden="true">
              <path d="M3 10 H17 M6 7 L3 10 L6 13 M14 7 L17 10 L14 13" fill="none" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </div>
        <p className="figure-label compare-wipe-label is-before"><b>Şekil 4</b> — Öncesi</p>
        <p className="figure-label compare-wipe-label is-after">Sonrası</p>
      </div>
    )
  }

  return (
    <div className="compare-side-by-side">
      <figure className="compare-figure">
        <figcaption className="figure-label"><b>Şekil 4a</b> — Öncesi</figcaption>
        <div className="compare-viewport">{before}</div>
        <MeasureTable values={beforeMeasures} />
      </figure>
      <figure className="compare-figure">
        <figcaption className="figure-label"><b>Şekil 4b</b> — Sonrası</figcaption>
        <div className="compare-viewport">{after}</div>
        <MeasureTable values={afterMeasures} baseline={beforeMeasures} />
      </figure>
    </div>
  )
}
