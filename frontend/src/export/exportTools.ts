import { jsPDF } from 'jspdf'
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js'
import type { Object3D } from 'three'
import { displayToolUnit } from '../tools/types'
import type { NoseRegions } from '../tools/types'
import { buildChangesJson } from '../lib/noseTools'

const EMPTY_REGIONS: NoseRegions = { version: 1, units: 'meters', vertex_count: 5023, landmarks: {}, tools: [] }

export interface ChangeEntry {
  t: number
  tool: string
  value: number
}

function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/** Değişiklik JSON'u (contracts/changes.schema.json + Türkçe etiketli `edits`): lib/noseTools `buildChangesJson`. */
export function downloadChanges(
  modelId: string,
  regions: NoseRegions | null,
  values: Record<string, number>,
  history: ChangeEntry[],
) {
  const edits: Record<string, number> = {}
  for (const tool of regions?.tools ?? []) {
    const value = values[tool.id]
    if (value !== undefined && value !== tool.default) edits[tool.id] = value
  }
  const content = buildChangesJson(modelId, regions ?? EMPTY_REGIONS, edits, history)
  saveBlob(
    new Blob([JSON.stringify(content, null, 2)], { type: 'application/json' }),
    `nose3d-${modelId}-changes.json`,
  )
}

export function downloadEditedGlb(scene: Object3D, modelId: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const exporter = new GLTFExporter()
    exporter.parse(
      scene,
      (result) => {
        if (!(result instanceof ArrayBuffer)) {
          reject(new Error('GLB dışa aktarma beklenmeyen bir yanıt döndürdü.'))
          return
        }
        saveBlob(new Blob([result], { type: 'model/gltf-binary' }), `nose3d-${modelId}.glb`)
        resolve()
      },
      (error) => reject(error),
      { binary: true },
    )
  })
}

export function downloadPlanPdf(
  modelId: string,
  values: Record<string, number>,
  regions: NoseRegions | null,
  screenshot: string | null,
) {
  const document = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' })
  document.setFont('helvetica', 'bold')
  document.setFontSize(18)
  document.text('nose3d · Simülasyon paftası', 14, 18)
  document.setFont('helvetica', 'normal')
  document.setFontSize(10)
  document.text(`Model: ${modelId}`, 14, 26)
  document.text(`Tarih: ${new Date().toLocaleString('tr-TR')}`, 14, 32)

  if (screenshot) {
    document.addImage(screenshot, 'PNG', 14, 40, 182, 102, undefined, 'FAST')
  }

  document.setFont('helvetica', 'bold')
  document.text('Araç değerleri', 14, 154)
  document.setFont('helvetica', 'normal')
  const toolLabels = new Map((regions?.tools ?? []).map((tool) => [tool.id, tool]))
  let y = 162
  for (const [id, value] of Object.entries(values)) {
    const tool = toolLabels.get(id)
    if (!tool) continue
    document.text(`${tool.label_tr}: ${value} ${displayToolUnit(tool.unit)}`, 14, y)
    y += 6
    if (y > 265) break
  }

  document.setFontSize(9)
  document.text('Bu araç tıbbi karar yerine geçmez.', 14, 285)
  document.save(`nose3d-${modelId}-pafta.pdf`)
}
