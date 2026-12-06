import { Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import { BufferAttribute, BufferGeometry, Group, Mesh, MeshStandardMaterial, type Material } from 'three'

/*
 * Ana sayfa vitrini: örnek FLAME kafa (public/sample/head.glb) yavaşça döner, burun öncesi ↔ sonrası arasında
 * yumuşakça biçim değiştirir. "Sonrası" burada temsilidir: araç hattı (nose_regions) kullanılmaz, burun sırtı
 * en çok 4,5 mm indirilip uç 3,5 mm kaldırılarak elle üretilir. Gerçek kişi verisi yok.
 */

const MODEL_URL = '/sample/head.glb'
const CYCLE_MS = 3200

type Phase = 'before' | 'after'

function gauss(dx: number, dy: number, dz: number, sx: number, sy: number, sz: number) {
  return Math.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2 + (dz / sz) ** 2))
}

/** Temsilî rinoplasti: sırt kamburu azalır, uç hafif kalkar ve geri gelir, kanatlar bir miktar daralır. */
function afterPositions(base: Float32Array) {
  const out = new Float32Array(base)
  for (let i = 0; i < base.length; i += 3) {
    const x = base[i]
    const y = base[i + 1]
    const z = base[i + 2]
    const dorsum = gauss(x, y + 0.014, z - 0.044, 0.014, 0.016, 0.014)
    const tip = gauss(x, y + 0.034, z - 0.048, 0.015, 0.012, 0.014)
    const alar = gauss(x, y + 0.04, z - 0.032, 0.03, 0.012, 0.016)
    out[i] = x - x * 0.12 * alar
    out[i + 1] = y + 0.0035 * tip
    out[i + 2] = z - 0.0045 * dorsum - 0.0015 * tip
  }
  return out
}

/** Yumuşak normaller; UV dikişinde aynı konumdaki kopyalar ortak normal alır (dikiş çizgisi görünmez). */
export function smoothNormals(geometry: BufferGeometry, positions: Float32Array) {
  const temp = new BufferGeometry()
  temp.setAttribute('position', new BufferAttribute(positions, 3))
  if (geometry.index) temp.setIndex(geometry.index)
  temp.computeVertexNormals()
  const normals = temp.getAttribute('normal').array as Float32Array
  const groups = new Map<string, number[]>()
  for (let v = 0; v < positions.length / 3; v += 1) {
    const key = `${positions[v * 3].toFixed(5)},${positions[v * 3 + 1].toFixed(5)},${positions[v * 3 + 2].toFixed(5)}`
    const list = groups.get(key)
    if (list) list.push(v)
    else groups.set(key, [v])
  }
  for (const list of groups.values()) {
    if (list.length < 2) continue
    let nx = 0
    let ny = 0
    let nz = 0
    for (const v of list) {
      nx += normals[v * 3]
      ny += normals[v * 3 + 1]
      nz += normals[v * 3 + 2]
    }
    const length = Math.hypot(nx, ny, nz) || 1
    for (const v of list) {
      normals[v * 3] = nx / length
      normals[v * 3 + 1] = ny / length
      normals[v * 3 + 2] = nz / length
    }
  }
  temp.dispose()
  return new BufferAttribute(normals, 3)
}

function MorphingHead({ phase }: { phase: Phase }) {
  const { scene } = useGLTF(MODEL_URL)
  const groupRef = useRef<Group>(null)
  const meshRef = useRef<Mesh | null>(null)
  const influence = useRef(0)

  const head = useMemo(() => {
    const root = scene.clone(true)
    root.traverse((object) => {
      const mesh = object as Mesh
      if (!mesh.isMesh) return
      const geometry = mesh.geometry.clone()
      const base = geometry.getAttribute('position').array as Float32Array
      const after = afterPositions(base)
      geometry.setAttribute('normal', smoothNormals(geometry, base))
      geometry.morphAttributes.position = [new BufferAttribute(after, 3)]
      geometry.morphAttributes.normal = [smoothNormals(geometry, after)]
      geometry.morphTargetsRelative = false
      mesh.geometry = geometry
      const source = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material) as Material & { map?: unknown }
      const map = (source as MeshStandardMaterial).map ?? null
      mesh.material = new MeshStandardMaterial({
        map,
        color: map ? '#ffffff' : '#d9d3cb',
        roughness: 0.78,
        metalness: 0,
      })
      mesh.updateMorphTargets()
      meshRef.current = mesh
    })
    return root
  }, [scene])

  useEffect(() => () => {
    head.traverse((object) => {
      const mesh = object as Mesh
      if (!mesh.isMesh) return
      mesh.geometry.dispose()
      ;(mesh.material as Material).dispose()
    })
  }, [head])

  useFrame(({ clock }, delta) => {
    const target = phase === 'after' ? 1 : 0
    // Kritik sönümlü yaklaşım: ~0,6 s'de yeni biçime oturur
    influence.current += (target - influence.current) * Math.min(1, delta * 5)
    const mesh = meshRef.current
    if (mesh?.morphTargetInfluences) mesh.morphTargetInfluences[0] = influence.current
    // Önden sağ profile doğru salınım: burun hem önden hem yandan görünür
    if (groupRef.current) groupRef.current.rotation.y = 0.75 + Math.sin(clock.elapsedTime * 0.45) * 0.85
  })

  return (
    <group ref={groupRef}>
      {/* Orijin gözlerin ortası; kafa kendi merkezi (z ≈ −6 cm) etrafında dönsün */}
      <primitive object={head} position={[0, 0.045, 0.064]} />
    </group>
  )
}

export default function HeroHead3D() {
  const [phase, setPhase] = useState<Phase>('before')
  const [auto, setAuto] = useState(true)

  useEffect(() => {
    if (!auto) return
    const timer = window.setInterval(() => setPhase((value) => (value === 'before' ? 'after' : 'before')), CYCLE_MS)
    return () => window.clearInterval(timer)
  }, [auto])

  function choose(next: Phase) {
    setAuto(false)
    setPhase(next)
  }

  return (
    <div className="lp-3d">
      <div className="lp-3d-glow" aria-hidden="true" />
      <Canvas
        className="lp-3d-canvas"
        dpr={[1, 2]}
        camera={{ position: [0, 0, 0.72], fov: 30, near: 0.01, far: 5 }}
        gl={{ alpha: true, antialias: true }}
        aria-label="Dönen 3D kafa modeli: burnun öncesi ve sonrası"
      >
        <hemisphereLight args={['#ffffff', '#efe9cc', 1.5]} />
        <directionalLight position={[0.4, 0.5, 1]} intensity={1.1} />
        <directionalLight position={[-0.6, 0.2, -0.4]} intensity={0.35} />
        <Suspense fallback={null}>
          <MorphingHead phase={phase} />
        </Suspense>
      </Canvas>
      <div className="lp-3d-toggle" role="group" aria-label="Öncesi / Sonrası">
        <button type="button" className={phase === 'before' ? 'is-active' : ''} aria-pressed={phase === 'before'} onClick={() => choose('before')}>
          Öncesi
        </button>
        <button type="button" className={phase === 'after' ? 'is-active' : ''} aria-pressed={phase === 'after'} onClick={() => choose('after')}>
          Sonrası
        </button>
      </div>
      <div className="lp-3d-chips" aria-hidden="true">
        <span>Burun sırtı <b className="num">{phase === 'after' ? '−4,5 mm' : '0,0 mm'}</b></span>
        <span>Burun ucu yukarı <b className="num">{phase === 'after' ? '+3,5 mm' : '0,0 mm'}</b></span>
      </div>
    </div>
  )
}

useGLTF.preload(MODEL_URL)
