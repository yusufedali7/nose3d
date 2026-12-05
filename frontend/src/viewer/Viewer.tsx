// Sahibi: C — sahne, OrbitControls, örnek GLB yükleme
import { Suspense, useEffect, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { Center, OrbitControls, useGLTF } from '@react-three/drei'

const SAMPLE_GLB_URL = '/sample/head.glb'

/** Dosya gerçekten GLB mi? (Vite, olmayan yollar için index.html döndürebilir.) */
async function sampleGlbExists(url: string): Promise<boolean> {
  try {
    const res = await fetch(url)
    if (!res.ok) return false
    const head = new Uint8Array(await res.arrayBuffer(), 0, 4)
    return String.fromCharCode(...head) === 'glTF'
  } catch {
    return false
  }
}

function HeadModel({ url }: { url: string }) {
  const { scene } = useGLTF(url)
  return (
    <Center>
      <primitive object={scene} />
    </Center>
  )
}

/** GLB yokken yer tutucu: 10 cm'lik küp (birim metre). */
function PlaceholderCube() {
  return (
    <mesh>
      <boxGeometry args={[0.1, 0.1, 0.1]} />
      <meshStandardMaterial color="#c9a88f" />
    </mesh>
  )
}

export default function Viewer() {
  const [hasSample, setHasSample] = useState<boolean | null>(null)

  useEffect(() => {
    sampleGlbExists(SAMPLE_GLB_URL).then(setHasSample)
  }, [])

  return (
    <Canvas camera={{ position: [0, 0, 0.5], fov: 35, near: 0.01, far: 10 }}>
      <ambientLight intensity={0.6} />
      <directionalLight position={[0.5, 1, 1]} intensity={1.2} />
      <Suspense fallback={null}>
        {hasSample ? <HeadModel url={SAMPLE_GLB_URL} /> : hasSample === false && <PlaceholderCube />}
      </Suspense>
      <OrbitControls makeDefault enableDamping />
    </Canvas>
  )
}
