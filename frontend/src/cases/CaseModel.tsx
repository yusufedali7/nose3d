/**
 * Vaka kartında küçük 3D örnek: ortalama FLAME kafası (public/sample/head.glb, gerçek kişi DEĞİL) üzerinde vakanın
 * değişiklikleri GERÇEK burun araçlarıyla (public/sample/nose_regions.json, uygulamadaki kaydırıcılarla aynı hesap)
 * uygulanır; öncesi ↔ sonrası yumuşakça gidip gelir. Model ya da bölgeler yüklenemezse çizim (CaseSketch) gösterilir.
 */
import { Component, Suspense, use, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import { BufferAttribute, Group, Mesh, MeshStandardMaterial, type Material } from 'three'
import { applyTools, seamMapFromPositions, type NoseRegions } from '../lib/noseTools'
import { smoothNormals } from '../landing/HeroHead3D'
import type { CaseSketch } from './demoCases'

const MODEL_URL = '/sample/head.glb'
const REGIONS_URL = '/sample/nose_regions.json'
const CYCLE_MS = 1800

let regionsPromise: Promise<NoseRegions> | null = null
function loadRegions(): Promise<NoseRegions> {
  regionsPromise ??= fetch(REGIONS_URL).then((r) => {
    if (!r.ok) throw new Error(`${REGIONS_URL}: ${r.status}`)
    return r.json() as Promise<NoseRegions>
  })
  return regionsPromise
}

function CaseHead({ changes, kind, phase }: { changes: Record<string, number>; kind: CaseSketch; phase: 'before' | 'after' }) {
  const regions = use(loadRegions())
  const { scene } = useGLTF(MODEL_URL)
  const meshRef = useRef<Mesh | null>(null)
  const influence = useRef(0)

  const head = useMemo(() => {
    const root = scene.clone(true)
    root.traverse((object) => {
      const mesh = object as Mesh
      if (!mesh.isMesh) return
      const geometry = mesh.geometry.clone()
      const base = geometry.getAttribute('position').array as Float32Array
      const after = applyTools(base, regions, changes, seamMapFromPositions(base))
      geometry.setAttribute('normal', smoothNormals(geometry, base))
      geometry.morphAttributes.position = [new BufferAttribute(after, 3)]
      geometry.morphAttributes.normal = [smoothNormals(geometry, after)]
      geometry.morphTargetsRelative = false
      mesh.geometry = geometry
      const source = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material) as MeshStandardMaterial
      const map = source?.map ?? null
      mesh.material = new MeshStandardMaterial({ map, color: map ? '#ffffff' : '#d9d3cb', roughness: 0.78, metalness: 0 })
      mesh.updateMorphTargets()
      meshRef.current = mesh
    })
    return root
  }, [scene, regions, changes])

  useEffect(() => () => {
    head.traverse((object) => {
      const mesh = object as Mesh
      if (!mesh.isMesh) return
      mesh.geometry.dispose()
      ;(mesh.material as Material).dispose()
    })
  }, [head])

  const groupRef = useRef<Group>(null)
  useFrame((_, delta) => {
    const target = phase === 'after' ? 1 : 0
    influence.current += (target - influence.current) * Math.min(1, delta * 6)
    const mesh = meshRef.current
    if (mesh?.morphTargetInfluences) mesh.morphTargetInfluences[0] = influence.current
  })

  // Profil: burun ekranın sağına bakar (çizimlerle aynı yön), kare burun + dudağa ortalı; ön: karşıdan, hafif üstten
  const profile = kind === 'profile'
  return (
    <group position={profile ? [-0.062, 0.03, 0] : [0, 0.03, 0]}>
      <group ref={groupRef} rotation={[profile ? 0 : 0.12, profile ? Math.PI / 2 : 0, 0]}>
        <primitive object={head} />
      </group>
    </group>
  )
}

class Fallback extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children
  }
}

export default function CaseModel({ changes, kind, fallback }: { changes: Record<string, number>; kind: CaseSketch; fallback: ReactNode }) {
  const [phase, setPhase] = useState<'before' | 'after'>('before')
  useEffect(() => {
    const timer = window.setInterval(() => setPhase((p) => (p === 'before' ? 'after' : 'before')), CYCLE_MS)
    return () => window.clearInterval(timer)
  }, [])
  return (
    <Fallback fallback={fallback}>
      <div className="case-model" aria-label="Ortalama örnek kafada bu vakanın öncesi ve sonrası">
        <Canvas dpr={[1, 2]} camera={{ position: [0, 0, 0.3], fov: 22, near: 0.01, far: 5 }} gl={{ antialias: true, alpha: true }}>
          <ambientLight intensity={0.75} />
          <directionalLight position={[0.4, 0.5, 0.8]} intensity={1.6} />
          <directionalLight position={[-0.6, 0.2, 0.3]} intensity={0.5} />
          <Suspense fallback={null}>
            <CaseHead changes={changes} kind={kind} phase={phase} />
          </Suspense>
        </Canvas>
        <span className={`case-model-phase is-${phase}`}>{phase === 'before' ? 'Öncesi' : 'Sonrası'}</span>
      </div>
    </Fallback>
  )
}
