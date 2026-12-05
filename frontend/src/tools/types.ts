export type NoseView = 'front' | 'right45' | 'right90' | 'left45' | 'left90' | 'bottom'
export type NoseToolUnit = 'mm' | 'deg' | '%'

// Sözleşme ek alanları (lib/noseTools ile aynı): rotate → pivot_vertex (subnasale) + axis;
// sapma (%) → offsets_m (vertices ile aynı uzunlukta, 100 %'deki x kayması, metre).
export type NoseToolDirection =
  | { type: 'axis'; axis: [number, number, number]; offsets_m?: number[] }
  | { type: 'normal' }
  | { type: 'radial_x' }
  | { type: 'rotate'; axis?: [number, number, number]; pivot_vertex?: number }

export interface NoseTool {
  id: string
  label_tr: string
  unit: NoseToolUnit
  min: number
  max: number
  default: number
  view: NoseView
  symmetric: boolean
  vertices: number[]
  weights: number[]
  direction: NoseToolDirection
}

export interface NoseRegions {
  version: 1
  units: 'meters'
  vertex_count: 5023
  landmarks: Record<string, number>
  tools: NoseTool[]
}

export const NOSE_VIEWS: Array<{ id: NoseView; label: string }> = [
  { id: 'front', label: 'Ön' },
  { id: 'right45', label: 'Sağ 45°' },
  { id: 'right90', label: 'Sağ 90°' },
  { id: 'left45', label: 'Sol 45°' },
  { id: 'left90', label: 'Sol 90°' },
  { id: 'bottom', label: 'Alt' },
]

const VIEW_IDS = new Set<string>(NOSE_VIEWS.map(({ id }) => id))
const TOOL_UNITS = new Set<string>(['mm', 'deg', '%'])
const DIRECTIONS = new Set<string>(['axis', 'normal', 'radial_x', 'rotate'])

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function isVertexIndex(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value < 5023
}

function isToolUnit(value: unknown): value is NoseToolUnit {
  return typeof value === 'string' && TOOL_UNITS.has(value)
}

function isNoseView(value: unknown): value is NoseView {
  return typeof value === 'string' && VIEW_IDS.has(value)
}

function parseNumberArray(value: unknown): number[] | null {
  if (!Array.isArray(value)) return null
  const parsed: number[] = []
  for (const item of value) {
    if (!isFiniteNumber(item)) return null
    parsed.push(item)
  }
  return parsed
}

function parseVertexArray(value: unknown): number[] | null {
  if (!Array.isArray(value)) return null
  const parsed: number[] = []
  for (const item of value) {
    if (!isVertexIndex(item)) return null
    parsed.push(item)
  }
  return parsed
}

export function parseNoseRegions(value: unknown): NoseRegions | null {
  if (
    !isRecord(value) ||
    value.version !== 1 ||
    value.units !== 'meters' ||
    value.vertex_count !== 5023 ||
    !isRecord(value.landmarks) ||
    !Array.isArray(value.tools)
  ) {
    return null
  }

  const landmarks: Record<string, number> = {}
  for (const [name, index] of Object.entries(value.landmarks)) {
    if (!isVertexIndex(index)) return null
    landmarks[name] = index
  }
  if (!['pronasale', 'subnasale', 'nasion', 'alare_l', 'alare_r'].every((name) => name in landmarks)) {
    return null
  }

  const tools: NoseTool[] = []
  for (const rawTool of value.tools) {
    if (
      !isRecord(rawTool) ||
      typeof rawTool.id !== 'string' ||
      !/^[a-z][a-z0-9_]*$/.test(rawTool.id) ||
      typeof rawTool.label_tr !== 'string' ||
      rawTool.label_tr.length === 0 ||
      !isToolUnit(rawTool.unit) ||
      !isFiniteNumber(rawTool.min) ||
      !isFiniteNumber(rawTool.max) ||
      !isFiniteNumber(rawTool.default) ||
      rawTool.min > rawTool.max ||
      rawTool.default < rawTool.min ||
      rawTool.default > rawTool.max ||
      !isNoseView(rawTool.view) ||
      typeof rawTool.symmetric !== 'boolean' ||
      !Array.isArray(rawTool.vertices) ||
      !Array.isArray(rawTool.weights) ||
      rawTool.vertices.length !== rawTool.weights.length ||
      !isRecord(rawTool.direction) ||
      typeof rawTool.direction.type !== 'string' ||
      !DIRECTIONS.has(rawTool.direction.type)
    ) {
      return null
    }

    const vertices = parseVertexArray(rawTool.vertices)
    const weights = parseNumberArray(rawTool.weights)
    if (
      !vertices ||
      !weights ||
      weights.length !== vertices.length ||
      !weights.every((weight) => weight >= 0 && weight <= 1)
    ) {
      return null
    }

    let direction: NoseToolDirection
    switch (rawTool.direction.type) {
      case 'axis': {
        const axis = parseNumberArray(rawTool.direction.axis)
        if (!axis || axis.length !== 3) return null
        direction = { type: 'axis', axis: [axis[0], axis[1], axis[2]] }
        if (rawTool.direction.offsets_m !== undefined) {
          const offsets = parseNumberArray(rawTool.direction.offsets_m)
          if (!offsets || offsets.length !== vertices.length) return null
          direction.offsets_m = offsets
        }
        if (rawTool.unit === '%' && !direction.offsets_m) return null
        break
      }
      case 'normal':
        direction = { type: 'normal' }
        break
      case 'radial_x':
        direction = { type: 'radial_x' }
        break
      case 'rotate': {
        const pivot = rawTool.direction.pivot_vertex ?? landmarks.subnasale
        if (!isVertexIndex(pivot)) return null
        const axis = rawTool.direction.axis === undefined ? [-1, 0, 0] : parseNumberArray(rawTool.direction.axis)
        if (!axis || axis.length !== 3) return null
        direction = { type: 'rotate', axis: [axis[0], axis[1], axis[2]], pivot_vertex: pivot }
        break
      }
      default:
        return null
    }

    tools.push({
      id: rawTool.id,
      label_tr: rawTool.label_tr,
      unit: rawTool.unit,
      min: rawTool.min,
      max: rawTool.max,
      default: rawTool.default,
      view: rawTool.view,
      symmetric: rawTool.symmetric,
      vertices,
      weights,
      direction,
    })
  }

  return {
    version: 1,
    units: 'meters',
    vertex_count: 5023,
    landmarks,
    tools,
  }
}

export function getDefaultToolValues(regions: NoseRegions | null): Record<string, number> {
  return Object.fromEntries((regions?.tools ?? []).map((tool) => [tool.id, tool.default]))
}

export function displayToolUnit(unit: NoseToolUnit): string {
  return unit === 'deg' ? '°' : unit
}
