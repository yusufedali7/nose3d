import { BufferAttribute, Mesh, Object3D, Vector3 } from 'three'
import type { Material } from 'three'
import { applyTools, FLAME_VERTEX_COUNT, seamMapFromPositions } from '../lib/noseTools'
import type { Edits } from '../lib/noseTools'
import type { NoseRegions } from './types'

export interface SceneEdit {
  scene: Object3D
  supported: boolean
  issue: string
  landmarks: Record<string, Vector3>
  maxDisplacementMm: number
}

interface MeshGeometry {
  mesh: Mesh
  offset: number
  count: number
}

/** GLB başına bir kez: FLAME + dikiş kopyalarının değişmeyen konumları ve dikiş haritası. */
interface BaseCache {
  positions: Float32Array
  duplicateOf: Int32Array
}
const baseCache = new WeakMap<Object3D, BaseCache>()

function pointAt(positions: Float32Array, index: number): Vector3 {
  const offset = index * 3
  return new Vector3(positions[offset], positions[offset + 1], positions[offset + 2])
}

function materialsOf(mesh: Mesh): Material[] {
  return Array.isArray(mesh.material) ? mesh.material : [mesh.material]
}

function cloneMaterial(mesh: Mesh) {
  mesh.material = Array.isArray(mesh.material)
    ? mesh.material.map((material) => material.clone())
    : mesh.material.clone()
}

/** GLTFLoader, NORMAL'i olmayan GLB'lerde flatShading açar; normalleri hesapladığımız için yumuşak gölgelendir. */
function applySmoothShading(mesh: Mesh) {
  for (const material of materialsOf(mesh)) {
    if ('flatShading' in material && material.flatShading) {
      material.flatShading = false
      material.needsUpdate = true
    }
  }
}

function setDifferenceColors(meshes: MeshGeometry[], positions: Float32Array, base: Float32Array) {
  let maxDistance = 0
  for (let i = 0; i < positions.length; i += 3) {
    const dx = positions[i] - base[i]
    const dy = positions[i + 1] - base[i + 1]
    const dz = positions[i + 2] - base[i + 2]
    maxDistance = Math.max(maxDistance, Math.sqrt(dx * dx + dy * dy + dz * dz))
  }
  const range = Math.max(maxDistance, 0.0001)

  for (const entry of meshes) {
    const colors = new Float32Array(entry.count * 3)
    for (let local = 0; local < entry.count; local += 1) {
      const offset = (entry.offset + local) * 3
      const dx = positions[offset] - base[offset]
      const dy = positions[offset + 1] - base[offset + 1]
      const dz = positions[offset + 2] - base[offset + 2]
      const intensity = Math.min(1, Math.sqrt(dx * dx + dy * dy + dz * dz) / range)
      const colorOffset = local * 3
      // Kâğıt (#efebe2, değişim yok) → teknik kalem kırmızısı (#c2361f, en çok değişim)
      colors[colorOffset] = 0.937 - intensity * 0.176
      colors[colorOffset + 1] = 0.922 - intensity * 0.71
      colors[colorOffset + 2] = 0.886 - intensity * 0.764
    }

    entry.mesh.geometry.setAttribute('color', new BufferAttribute(colors, 3))
    for (const material of materialsOf(entry.mesh)) {
      if ('vertexColors' in material) {
        material.vertexColors = true
        material.needsUpdate = true
      }
    }
  }
}

/**
 * Kaynak GLB'nin bir kopyasına burun araçlarını uygular. Deformasyon `lib/noseTools` (backend `apply_tools`
 * ile birebir, altın testli): vertex i < 5023 FLAME vertex i; UV dikiş kopyaları (≥ 5023) kaynaklarının
 * yer değiştirmesini alır (`seamMapFromPositions`). Değerler aracın biriminde; `tool.default` farkı uygulanır.
 */
export function createSceneEdit(
  source: Object3D,
  regions: NoseRegions | null,
  values: Record<string, number>,
  showDifference: boolean,
): SceneEdit {
  const scene = source.clone(true)
  const meshes: MeshGeometry[] = []
  let offset = 0

  scene.traverse((object) => {
    if (!(object instanceof Mesh)) return
    object.geometry = object.geometry.clone()
    cloneMaterial(object)
    if (!object.geometry.getAttribute('normal')) object.geometry.computeVertexNormals()
    applySmoothShading(object)
    const position = object.geometry.getAttribute('position')
    if (!position || position.itemSize !== 3) return
    meshes.push({ mesh: object, offset, count: position.count })
    offset += position.count
  })

  const empty = { scene, supported: false, issue: '', landmarks: {}, maxDisplacementMm: 0 }
  if (!regions) {
    return { ...empty, issue: 'Burun bölgeleri verisi yüklenemedi; model yalnızca görüntülenebilir.' }
  }
  if (offset < regions.vertex_count || regions.vertex_count !== FLAME_VERTEX_COUNT || meshes.length === 0) {
    return {
      ...empty,
      issue: 'Bu GLB burun araçları için gereken FLAME vertex sırasını taşımıyor; model yalnızca görüntülenebilir.',
    }
  }

  let cache = baseCache.get(source)
  if (!cache || cache.positions.length !== offset * 3) {
    const positions = new Float32Array(offset * 3)
    for (const entry of meshes) {
      positions.set(entry.mesh.geometry.getAttribute('position').array as ArrayLike<number>, entry.offset * 3)
    }
    cache = { positions, duplicateOf: seamMapFromPositions(positions) }
    baseCache.set(source, cache)
  }

  const edits: Edits = {}
  for (const tool of regions.tools) {
    const value = values[tool.id] ?? tool.default
    if (value !== tool.default && tool.vertices.length > 0) edits[tool.id] = value - tool.default
  }
  const positions = applyTools(cache.positions, regions, edits, cache.duplicateOf)

  for (const entry of meshes) {
    const geometry = entry.mesh.geometry
    const position = geometry.getAttribute('position')
    position.array.set(positions.subarray(entry.offset * 3, (entry.offset + entry.count) * 3))
    position.needsUpdate = true
    geometry.computeVertexNormals()
    geometry.computeBoundingBox()
    geometry.computeBoundingSphere()
  }

  let maxDisplacement = 0
  for (let i = 0; i < positions.length; i += 3) {
    const dx = positions[i] - cache.positions[i]
    const dy = positions[i + 1] - cache.positions[i + 1]
    const dz = positions[i + 2] - cache.positions[i + 2]
    maxDisplacement = Math.max(maxDisplacement, Math.sqrt(dx * dx + dy * dy + dz * dz))
  }

  if (showDifference) setDifferenceColors(meshes, positions, cache.positions)

  const landmarks = Object.fromEntries(
    Object.entries(regions.landmarks).map(([name, index]) => [name, pointAt(positions, index)]),
  )

  return {
    scene,
    supported: true,
    issue: '',
    landmarks,
    maxDisplacementMm: maxDisplacement * 1000,
  }
}
