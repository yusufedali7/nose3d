/**
 * Teknik çizim ölçü katmanı: modelden ÖLÇÜLEN değerleri ekranda ölçü çizgisi ve açı yayı olarak çizer.
 *  - Burun uzunluğu: nasion → pronasale (3B uzaklık), iki ucu oklu ince kırmızı çizgi.
 *  - Burun ucu açısı: pronasale köşesinde nasion ve subnasale yönleri arasındaki 3B açı.
 *  - Kanat genişliği: alare_l → alare_r (görünümde yeterince uzunsa).
 * Değerler React ile (yalnızca model/araç değişince), konumlar her karede doğrudan DOM'a yazılır.
 */
import { useId } from 'react'
import type { MutableRefObject } from 'react'
import { useFrame } from '@react-three/fiber'
import { Vector3 } from 'three'
import type { Object3D } from 'three'

export interface DimensionValues {
  lengthMm: number | null
  tipAngleDeg: number | null
  widthMm: number | null
}

type Pt = [number, number]

export interface DimensionElements {
  length?: SVGGElement | null
  lengthExt?: SVGPathElement | null
  lengthLine?: SVGPathElement | null
  lengthLabel?: SVGTextElement | null
  angle?: SVGGElement | null
  angleArc?: SVGPathElement | null
  angleLegs?: SVGPathElement | null
  angleLabel?: SVGTextElement | null
  width?: SVGGElement | null
  widthExt?: SVGPathElement | null
  widthLine?: SVGPathElement | null
  widthLabel?: SVGTextElement | null
}

const MIN_SCREEN_PX = 18

function formatNumber(value: number, digits: number) {
  return value.toFixed(digits).replace('.', ',').replace('-', '−')
}

export function tipAngleDegrees(landmarks: Record<string, Vector3>): number | null {
  const tip = landmarks.pronasale
  const nasion = landmarks.nasion
  const subnasale = landmarks.subnasale
  if (!tip || !nasion || !subnasale) return null
  const a = nasion.clone().sub(tip)
  const b = subnasale.clone().sub(tip)
  if (a.lengthSq() === 0 || b.lengthSq() === 0) return null
  return (a.angleTo(b) * 180) / Math.PI
}

/** Canvas DIŞINDA: SVG katmanı. Öğeleri `elements` nesnesine kaydeder. */
export function DimensionSvg({
  values,
  elements,
}: {
  values: DimensionValues
  elements: MutableRefObject<DimensionElements>
}) {
  const id = useId().replace(/:/g, '')
  const arrowRed = `dim-arrow-red-${id}`
  const arrowInk = `dim-arrow-ink-${id}`
  const el = elements.current
  return (
    <svg className="dimension-overlay" aria-hidden="true">
      <defs>
        <marker id={arrowRed} viewBox="0 0 10 10" refX="10" refY="5" markerWidth="9" markerHeight="9" orient="auto-start-reverse" markerUnits="userSpaceOnUse">
          <path d="M0 1.5 L10 5 L0 8.5 Z" fill="#1492bd" />
        </marker>
        <marker id={arrowInk} viewBox="0 0 10 10" refX="10" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse" markerUnits="userSpaceOnUse">
          <path d="M0 1.5 L10 5 L0 8.5 Z" fill="#23272b" />
        </marker>
      </defs>
      {values.lengthMm !== null && (
        <g ref={(node) => { el.length = node }} className="dim dim-red" style={{ display: 'none' }}>
          <path ref={(node) => { el.lengthExt = node }} className="dim-ext" />
          <path ref={(node) => { el.lengthLine = node }} className="dim-line" markerStart={`url(#${arrowRed})`} markerEnd={`url(#${arrowRed})`} />
          <text ref={(node) => { el.lengthLabel = node }} className="dim-label">{formatNumber(values.lengthMm, 1)} mm</text>
        </g>
      )}
      {values.tipAngleDeg !== null && (
        <g ref={(node) => { el.angle = node }} className="dim dim-red" style={{ display: 'none' }}>
          <path ref={(node) => { el.angleLegs = node }} className="dim-ext" />
          <path ref={(node) => { el.angleArc = node }} className="dim-line" />
          <text ref={(node) => { el.angleLabel = node }} className="dim-label">{formatNumber(values.tipAngleDeg, 0)}°</text>
        </g>
      )}
      {values.widthMm !== null && (
        <g ref={(node) => { el.width = node }} className="dim dim-ink" style={{ display: 'none' }}>
          <path ref={(node) => { el.widthExt = node }} className="dim-ext" />
          <path ref={(node) => { el.widthLine = node }} className="dim-line" markerStart={`url(#${arrowInk})`} markerEnd={`url(#${arrowInk})`} />
          <text ref={(node) => { el.widthLabel = node }} className="dim-label">{formatNumber(values.widthMm, 1)} mm</text>
        </g>
      )}
    </svg>
  )
}

const tmp = new Vector3()

/** Canvas İÇİNDE: her karede landmark'ları ekrana izdüşürüp SVG öğelerini konumlar. */
export function DimensionProjector({
  landmarks,
  groupRef,
  elements,
}: {
  landmarks: Record<string, Vector3>
  groupRef: MutableRefObject<Object3D | null>
  elements: MutableRefObject<DimensionElements>
}) {
  useFrame(({ camera, size }) => {
    const group = groupRef.current
    const el = elements.current
    if (!group) return
    const project = (point: Vector3 | undefined): Pt | null => {
      if (!point) return null
      tmp.copy(point).applyMatrix4(group.matrixWorld).project(camera)
      if (tmp.z > 1) return null
      return [((tmp.x + 1) / 2) * size.width, ((1 - tmp.y) / 2) * size.height]
    }
    tmp.set(0, 0, 0).applyMatrix4(group.matrixWorld).project(camera)
    const center: Pt = [((tmp.x + 1) / 2) * size.width, ((1 - tmp.y) / 2) * size.height]

    const nasion = project(landmarks.nasion)
    const tip = project(landmarks.pronasale)
    const subnasale = project(landmarks.subnasale)
    const alareL = project(landmarks.alare_l)
    const alareR = project(landmarks.alare_r)

    placeDimension(el.length, el.lengthExt, el.lengthLine, el.lengthLabel, nasion, tip, (n, mid) => dot(n, sub(mid, center)) > 0, 22)
    placeDimension(el.width, el.widthExt, el.widthLine, el.widthLabel, alareL, alareR, (n) => n[1] > 0, 16)
    placeAngle(el, tip, nasion, subnasale, tipAngleDegrees(landmarks))
    keepInside(el.lengthLabel, size.width)
    keepInside(el.widthLabel, size.width)
    keepInside(el.angleLabel, size.width)
  })
  return null
}

function sub(a: Pt, b: Pt): Pt {
  return [a[0] - b[0], a[1] - b[1]]
}
function add(a: Pt, b: Pt, k = 1): Pt {
  return [a[0] + b[0] * k, a[1] + b[1] * k]
}
function dot(a: Pt, b: Pt) {
  return a[0] * b[0] + a[1] * b[1]
}
function len(a: Pt) {
  return Math.hypot(a[0], a[1])
}
function norm(a: Pt): Pt {
  const l = len(a) || 1
  return [a[0] / l, a[1] / l]
}
function f(p: Pt) {
  return `${p[0].toFixed(1)} ${p[1].toFixed(1)}`
}

function placeDimension(
  group: SVGGElement | null | undefined,
  ext: SVGPathElement | null | undefined,
  line: SVGPathElement | null | undefined,
  label: SVGTextElement | null | undefined,
  a: Pt | null,
  b: Pt | null,
  outward: (normal: Pt, mid: Pt) => boolean,
  offset: number,
) {
  if (!group || !ext || !line || !label) return
  if (!a || !b || len(sub(b, a)) < MIN_SCREEN_PX) {
    group.style.display = 'none'
    return
  }
  const d = norm(sub(b, a))
  let n: Pt = [-d[1], d[0]]
  const mid: Pt = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
  if (!outward(n, mid)) n = [-n[0], -n[1]]
  const a2 = add(a, n, offset)
  const b2 = add(b, n, offset)
  ext.setAttribute('d', `M${f(add(a, n, 4))} L${f(add(a, n, offset + 5))} M${f(add(b, n, 4))} L${f(add(b, n, offset + 5))}`)
  line.setAttribute('d', `M${f(a2)} L${f(b2)}`)
  const labelAt = add(add(mid, n, offset), n, 14)
  label.setAttribute('x', labelAt[0].toFixed(1))
  label.setAttribute('y', labelAt[1].toFixed(1))
  // Etiket ölçü çizgisinin hangi yanındaysa o yana yaslanır.
  label.setAttribute('text-anchor', Math.abs(n[0]) < 0.35 ? 'middle' : n[0] > 0 ? 'start' : 'end')
  group.style.display = ''
}

function placeAngle(el: DimensionElements, tip: Pt | null, nasion: Pt | null, subnasale: Pt | null, trueDeg: number | null) {
  const { angle, angleArc, angleLegs, angleLabel } = el
  if (!angle || !angleArc || !angleLegs || !angleLabel) return
  if (!tip || !nasion || !subnasale) {
    angle.style.display = 'none'
    return
  }
  const v1 = sub(nasion, tip)
  const v2 = sub(subnasale, tip)
  const u1 = norm(v1)
  const u2 = norm(v2)
  const screenAngle = Math.acos(Math.max(-1, Math.min(1, dot(u1, u2))))
  // Yay yalnızca ekrandaki açı gerçek 3B açıya yakınken (yandan bakışta) çizilir; önden bakışta yanıltır.
  const screenDeg = (screenAngle * 180) / Math.PI
  if (trueDeg === null || len(v1) < 12 || len(v2) < 8 || Math.abs(screenDeg - trueDeg) > 20) {
    angle.style.display = 'none'
    return
  }
  const r = Math.min(28, len(v2) * 0.9, len(v1) * 0.6)
  const p1 = add(tip, u1, r)
  const p2 = add(tip, u2, r)
  const sweep = u1[0] * u2[1] - u1[1] * u2[0] > 0 ? 1 : 0
  angleArc.setAttribute('d', `M${f(p1)} A${r.toFixed(1)} ${r.toFixed(1)} 0 0 ${sweep} ${f(p2)}`)
  angleLegs.setAttribute('d', `M${f(tip)} L${f(add(tip, u1, r + 8))} M${f(tip)} L${f(add(tip, u2, r + 8))}`)
  const bisector = norm(add(u1, u2))
  const labelAt = add(tip, bisector, -20)
  angleLabel.setAttribute('x', labelAt[0].toFixed(1))
  angleLabel.setAttribute('y', (labelAt[1] + 4).toFixed(1))
  angleLabel.setAttribute('text-anchor', bisector[0] > 0.3 ? 'end' : bisector[0] < -0.3 ? 'start' : 'middle')
  angle.style.display = ''
}

/** Etiket alanın kenarından taşarsa içeri yaslanır (dar alanlar: yan yana, tablet). */
function keepInside(label: SVGTextElement | null | undefined, width: number) {
  if (!label || label.parentElement?.style.display === 'none') return
  const x = Number(label.getAttribute('x'))
  const anchor = label.getAttribute('text-anchor')
  const textWidth = label.getComputedTextLength?.() ?? 60
  const margin = 6
  const left = anchor === 'start' ? x : anchor === 'end' ? x - textWidth : x - textWidth / 2
  if (left + textWidth > width - margin) {
    label.setAttribute('text-anchor', 'end')
    label.setAttribute('x', (width - margin).toFixed(1))
  } else if (left < margin) {
    label.setAttribute('text-anchor', 'start')
    label.setAttribute('x', String(margin))
  }
}
