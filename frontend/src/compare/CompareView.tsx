import { useState } from 'react'
import type { RefObject } from 'react'
import Viewer from '../viewer/Viewer'
import type { ViewerHandle } from '../viewer/Viewer'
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

  const before = (
    <Viewer
      modelUrl={modelUrl}
      placeholder={placeholder}
      regions={regions}
      values={defaultValues}
      view={view}
      controlsEnabled={false}
      showMeasurements={showMeasurements}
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
    />
  )

  if (mode === 'wipe') {
    return (
      <div className="compare-wipe">
        <div className="compare-layer compare-layer-before">{before}</div>
        <div
          className="compare-layer compare-layer-after"
          style={{ clipPath: `inset(0 ${100 - wipePosition}% 0 0)` }}
        >
          {after}
        </div>
        <span className="compare-label compare-label-before">ÖNCE</span>
        <span className="compare-label compare-label-after">SONRA</span>
        <div className="wipe-control">
          <label htmlFor="wipe-position">Karşılaştırma çizgisi</label>
          <input
            id="wipe-position"
            type="range"
            min="10"
            max="90"
            value={wipePosition}
            onChange={(event) => setWipePosition(Number(event.currentTarget.value))}
          />
        </div>
      </div>
    )
  }

  return (
    <div className="compare-side-by-side">
      <section className="compare-viewport">
        <span className="compare-label">ÖNCE · Başlangıç modeli</span>
        {before}
      </section>
      <section className="compare-viewport">
        <span className="compare-label">SONRA · Düzenlenmiş model</span>
        {after}
      </section>
    </div>
  )
}
