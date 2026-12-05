import { BufferAttribute, Mesh, Object3D, Vector3 } from 'three'
import type { NoseRegions, NoseTool } from './types'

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
  basePositions: Float32Array
  normals: Float32Array
}

function metersFor(tool: NoseTool, value: number): number {
  const delta = value - tool.default
  if (tool.unit === 'mm') return delta / 1000
  if (tool.unit === '%') return (delta / 100) * 0.01
  return 0
}

function meshAtVertex(meshes: MeshGeometry[], vertex: number): { mesh: MeshGeometry; local: number } | null {
  const mesh = meshes.find((candidate) => vertex >= candidate.offset && vertex < candidate.offset + candidate.count)
  return mesh ? { mesh, local: vertex - mesh.offset } : null
}

function pointAt(positions: Float32Array, index: number): Vector3 {
  const offset = index * 3
  return new Vector3(positions[offset], positions[offset + 1], positions[offset + 2])
}

function cloneMaterial(mesh: Mesh) {
  mesh.material = Array.isArray(mesh.material)
    ? mesh.material.map((material) => material.clone())
    : mesh.material.clone()
}

function setDifferenceColors(meshes: MeshGeometry[], positions: Float32Array) {
  let maxDistance = 0
  for (const entry of meshes) {
    for (let local = 0; local < entry.count; local += 1) {
      const index = entry.offset + local
      const offset = index * 3
      const baseOffset = local * 3
      const dx = positions[offset] - entry.basePositions[baseOffset]
      const dy = positions[offset + 1] - entry.basePositions[baseOffset + 1]
      const dz = positions[offset + 2] - entry.basePositions[baseOffset + 2]
      maxDistance = Math.max(maxDistance, Math.sqrt(dx * dx + dy * dy + dz * dz))
    }
  }
  const range = Math.max(maxDistance, 0.0001)

  for (const entry of meshes) {
    const colors = new Float32Array(entry.count * 3)
    for (let local = 0; local < entry.count; local += 1) {
      const index = entry.offset + local
      const offset = index * 3
      const dx = positions[offset] - entry.basePositions[local * 3]
      const dy = positions[offset + 1] - entry.basePositions[local * 3 + 1]
      const dz = positions[offset + 2] - entry.basePositions[local * 3 + 2]
      const intensity = Math.min(1, Math.sqrt(dx * dx + dy * dy + dz * dz) / range)
      const colorOffset = local * 3
      colors[colorOffset] = 0.12 + intensity * 0.78
      colors[colorOffset + 1] = 0.68 - intensity * 0.48
      colors[colorOffset + 2] = 0.86 - intensity * 0.72
    }

    entry.mesh.geometry.setAttribute('color', new BufferAttribute(colors, 3))
    const materials = Array.isArray(entry.mesh.material) ? entry.mesh.material : [entry.mesh.material]
    for (const material of materials) {
      if ('vertexColors' in material) {
        material.vertexColors = true
        material.needsUpdate = true
      }
    }
  }
}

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
    const position = object.geometry.getAttribute('position')
    if (!position || position.itemSize !== 3) return
    if (!object.geometry.getAttribute('normal')) object.geometry.computeVertexNormals()
    const normal = object.geometry.getAttribute('normal')
    const basePositions = new Float32Array(position.array)
    const normals = new Float32Array(normal.array)
    meshes.push({
      mesh: object,
      offset,
      count: position.count,
      basePositions,
      normals,
    })
    offset += position.count
  })

  const empty = { scene, supported: false, issue: '', landmarks: {}, maxDisplacementMm: 0 }
  if (!regions) {
    return { ...empty, issue: 'Burun bölgeleri verisi yüklenemedi; model yalnızca görüntülenebilir.' }
  }
  if (offset !== regions.vertex_count || meshes.length === 0) {
    return {
      ...empty,
      issue: 'Bu GLB burun araçları için gereken FLAME vertex sırasını taşımıyor; model yalnızca görüntülenebilir.',
    }
  }

  const positions = new Float32Array(regions.vertex_count * 3)
  for (const entry of meshes) {
    positions.set(entry.basePositions, entry.offset * 3)
  }

  for (const tool of regions.tools) {
    const value = values[tool.id] ?? tool.default
    if (tool.vertices.length === 0 || value === tool.default) continue

    if (tool.direction.type === 'rotate') {
      const anchorIndex = regions.landmarks.subnasale
      const anchor = pointAt(positions, anchorIndex)
      const angle = -(value - tool.default) * Math.PI / 180
      const cosine = Math.cos(angle)
      const sine = Math.sin(angle)
      tool.vertices.forEach((vertex, index) => {
        const weight = tool.weights[index]
        const offset3 = vertex * 3
        const y = positions[offset3 + 1] - anchor.y
        const z = positions[offset3 + 2] - anchor.z
        positions[offset3 + 1] = anchor.y + (y * cosine - z * sine) * weight + y * (1 - weight)
        positions[offset3 + 2] = anchor.z + (y * sine + z * cosine) * weight + z * (1 - weight)
      })
      continue
    }

    if (tool.direction.type === 'radial_x' && tool.id === 'deviation' && tool.unit === '%') {
      const proportion = Math.max(0, Math.min(100, value)) / 100
      tool.vertices.forEach((vertex, index) => {
        const offset3 = vertex * 3
        const originalX = meshAtVertex(meshes, vertex)
        if (!originalX) return
        const original = originalX.mesh.basePositions[originalX.local * 3]
        const weight = tool.weights[index]
        positions[offset3] = original + (positions[offset3] - original) * (1 - proportion * weight)
      })
      continue
    }

    const distance = metersFor(tool, value)
    tool.vertices.forEach((vertex, index) => {
      const target = meshAtVertex(meshes, vertex)
      if (!target) return
      const { mesh, local } = target
      const offset3 = vertex * 3
      const weight = tool.weights[index]
      if (tool.direction.type === 'axis') {
        const [x, y, z] = tool.direction.axis
        const length = Math.hypot(x, y, z) || 1
        positions[offset3] += (x / length) * distance * weight
        positions[offset3 + 1] += (y / length) * distance * weight
        positions[offset3 + 2] += (z / length) * distance * weight
      } else if (tool.direction.type === 'normal') {
        const normalOffset = local * 3
        positions[offset3] += mesh.normals[normalOffset] * distance * weight
        positions[offset3 + 1] += mesh.normals[normalOffset + 1] * distance * weight
        positions[offset3 + 2] += mesh.normals[normalOffset + 2] * distance * weight
      } else if (tool.direction.type === 'radial_x') {
        const originalX = mesh.basePositions[local * 3]
        positions[offset3] += Math.sign(originalX) * distance * weight
      }
    })
  }

  for (const entry of meshes) {
    const position = entry.mesh.geometry.getAttribute('position')
    position.array.set(positions.subarray(entry.offset * 3, (entry.offset + entry.count) * 3))
    position.needsUpdate = true
    entry.mesh.geometry.computeVertexNormals()
    entry.mesh.geometry.computeBoundingBox()
    entry.mesh.geometry.computeBoundingSphere()
  }

  let maxDisplacement = 0
  for (let vertex = 0; vertex < regions.vertex_count; vertex += 1) {
    const base = meshAtVertex(meshes, vertex)
    if (!base) continue
    const localOffset = base.local * 3
    const globalOffset = vertex * 3
    const dx = positions[globalOffset] - base.mesh.basePositions[localOffset]
    const dy = positions[globalOffset + 1] - base.mesh.basePositions[localOffset + 1]
    const dz = positions[globalOffset + 2] - base.mesh.basePositions[localOffset + 2]
    maxDisplacement = Math.max(maxDisplacement, Math.sqrt(dx * dx + dy * dy + dz * dz))
  }

  if (showDifference) setDifferenceColors(meshes, positions)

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
