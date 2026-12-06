/**
 * Vaka kartında 3D öncesi | sonrası, YAN YANA (tek WebGL bağlamı; ortadan kesme düzlemiyle bölünür).
 * Kafa: vakanın kendi dokulu modeli (case.model — uygulamada üretilmiş, gerçek yüz; git'e girmez) ya da
 * yoksa ortalama FLAME kafası (public/sample/head.glb, gerçek kişi DEĞİL).
 * "Sonrası", vakanın değerleri GERÇEK burun araçlarıyla (applyTools, kaydırıcılarla aynı hesap) uygulanarak üretilir.
 * Model ya da bölgeler yüklenemezse çizim (CaseSketch) gösterilir.
 */
import { Component, Suspense, use, useEffect, useMemo, type ReactNode } from 'react'
import { Canvas } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import { BufferAttribute, Mesh, MeshStandardMaterial, Plane, Vector3, type Material, type Object3D } from 'three'
import { applyTools, seamMapFromPositions, type NoseRegions } from '../lib/noseTools'
import { smoothNormals } from '../landing/HeroHead3D'
import type { CaseSketch } from './demoCases'

export const SAMPLE_MODEL = { glb_url: '/sample/head.glb', nose_regions_url: '/sample/nose_regions.json' }

/** Kamera: z=0,3 m, fov 22° → yaklaşık 11,6 cm yükseklik; her yarı bu genişlikte bir kare. */
const HALF = 0.058

const regionsCache = new Map<string, Promise<NoseRegions>>()
function loadRegions(url: string): Promise<NoseRegions> {
  let promise = regionsCache.get(url)
  if (!promise) {
    promise = fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`)
      return r.json() as Promise<NoseRegions>
    })
    regionsCache.set(url, promise)
  }
  return promise
}

/** Sol yarı x ≤ 0, sağ yarı x ≥ 0 kalır. */
const CLIP_BEFORE = [new Plane(new Vector3(-1, 0, 0), 0)]
const CLIP_AFTER = [new Plane(new Vector3(1, 0, 0), 0)]

function buildHead(scene: Object3D, regions: NoseRegions, changes: Record<string, number> | null, clip: Plane[]): Object3D {
  const root = scene.clone(true)
  root.traverse((object) => {
    const mesh = object as Mesh
    if (!mesh.isMesh) return
    const geometry = mesh.geometry.clone()
    const base = geometry.getAttribute('position').array as Float32Array
    if (changes) {
      const after = applyTools(base, regions, changes, seamMapFromPositions(base))
      geometry.setAttribute('position', new BufferAttribute(after, 3))
      geometry.setAttribute('normal', smoothNormals(geometry, after))
    } else {
      geometry.setAttribute('normal', smoothNormals(geometry, base))
    }
    geometry.morphAttributes = {}
    mesh.geometry = geometry
    const source = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material) as MeshStandardMaterial
    const map = source?.map ?? null
    mesh.material = new MeshStandardMaterial({ map, color: map ? '#ffffff' : '#d9d3cb', roughness: 0.78, metalness: 0, clippingPlanes: clip })
  })
  return root
}

function disposeHead(head: Object3D) {
  head.traverse((object) => {
    const mesh = object as Mesh
    if (!mesh.isMesh) return
    mesh.geometry.dispose()
    ;(mesh.material as Material).dispose()
  })
}

interface HeadsProps {
  changes: Record<string, number>
  kind: CaseSketch
  glbUrl: string
  regionsUrl: string
}

function BeforeAfterHeads({ changes, kind, glbUrl, regionsUrl }: HeadsProps) {
  const regions = use(loadRegions(regionsUrl))
  const { scene } = useGLTF(glbUrl)
  const before = useMemo(() => buildHead(scene, regions, null, CLIP_BEFORE), [scene, regions])
  const after = useMemo(() => buildHead(scene, regions, changes, CLIP_AFTER), [scene, regions, changes])
  useEffect(() => () => disposeHead(before), [before])
  useEffect(() => () => disposeHead(after), [after])

  // Profil: burun sağa bakar; kare burun + dudağa ortalanır. Ön: karşıdan, hafif üstten.
  const profile = kind === 'profile'
  const offsetX = profile ? -0.045 : 0
  const rotation: [number, number, number] = [profile ? 0 : 0.12, profile ? Math.PI / 2 : 0, 0]
  return (
    <>
      <group position={[-HALF + offsetX, 0.03, 0]}>
        <group rotation={rotation}><primitive object={before} /></group>
      </group>
      <group position={[HALF + offsetX, 0.03, 0]}>
        <group rotation={rotation}><primitive object={after} /></group>
      </group>
    </>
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

interface CaseModelProps {
  changes: Record<string, number>
  kind: CaseSketch
  /** Vakanın kendi 3D modeli; verilmezse ortalama örnek kafa */
  model?: { glb_url: string; nose_regions_url: string }
  fallback: ReactNode
}

export default function CaseModel({ changes, kind, model, fallback }: CaseModelProps) {
  const source = model ?? SAMPLE_MODEL
  const label = model ? 'Bu vakanın 3D modelinde öncesi ve sonrası' : 'Ortalama örnek kafada bu vakanın öncesi ve sonrası'
  return (
    <Fallback fallback={fallback}>
      <div className="case-media case-model" role="img" aria-label={label}>
        <Canvas
          dpr={[1, 2]}
          camera={{ position: [0, 0, 0.3], fov: 22, near: 0.01, far: 5 }}
          gl={{ antialias: true, alpha: true }}
          onCreated={({ gl }) => { gl.localClippingEnabled = true }}
        >
          <ambientLight intensity={0.75} />
          <directionalLight position={[0.4, 0.5, 0.8]} intensity={1.6} />
          <directionalLight position={[-0.6, 0.2, 0.3]} intensity={0.5} />
          <Suspense fallback={null}>
            <BeforeAfterHeads changes={changes} kind={kind} glbUrl={source.glb_url} regionsUrl={source.nose_regions_url} />
          </Suspense>
        </Canvas>
        <span className="case-media-label is-before">Öncesi</span>
        <span className="case-media-label is-after">Sonrası</span>
        {!model && <span className="case-media-note">Örnek kafa</span>}
      </div>
    </Fallback>
  )
}
