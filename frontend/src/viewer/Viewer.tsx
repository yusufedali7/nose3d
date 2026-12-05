import { Component, Suspense, forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react'
import type { MutableRefObject, ReactNode } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { Center, OrbitControls, useGLTF } from '@react-three/drei'
import { Mesh, NoToneMapping, Vector3 } from 'three'
import type { Object3D } from 'three'
import { createSceneEdit } from '../tools/deform'
import { DimensionProjector, DimensionSvg, tipAngleDegrees } from './DimensionOverlay'
import type { DimensionElements, DimensionValues } from './DimensionOverlay'
import type { NoseRegions, NoseView } from '../tools/types'

export interface ViewerHandle {
  getScene: () => Object3D | null
  capturePng: () => string | null
}

interface ViewerProps {
  modelUrl?: string | null
  placeholder?: boolean
  regions?: NoseRegions | null
  values?: Record<string, number>
  view?: NoseView
  controlsEnabled?: boolean
  showMeasurements?: boolean
  showDifference?: boolean
  onCapability?: (canEdit: boolean, issue: string) => void
  /** Modelden ölçülen değerler (karşılaştırma tablosu için). */
  onMeasurements?: (values: DimensionValues) => void
}

interface ViewerStatus {
  loaded: boolean
  issue: string
  lengthMm: number | null
  widthMm: number | null
  tipAngleDeg: number | null
  maxDisplacementMm: number
}

const EMPTY_VALUES: Record<string, number> = {}

// Kafa çerçevesi: +X = kişinin SOLU, Y yukarı, Z öne → "sağ" görünümler −X tarafında (kişinin sağ yanağı görünür).
// Kamera konumu hedefe göre ofsettir; alt görünüm burna (pronasale) bakar, diğerleri kafa merkezine.
const VIEW_CAMERAS: Record<NoseView, [number, number, number]> = {
  front: [0, 0, 0.5],
  right45: [-0.35, 0, 0.35],
  right90: [-0.5, 0, 0],
  left45: [0.35, 0, 0.35],
  left90: [0.5, 0, 0],
  bottom: [0, -0.35, 0.25],
}
const ORIGIN: [number, number, number] = [0, 0, 0]


function formatMm(value: number) {
  return `${value.toFixed(1).replace('.', ',')} mm`
}

function CameraPreset({
  view,
  enabled,
  noseTarget = null,
}: {
  view: NoseView
  enabled: boolean
  noseTarget?: [number, number, number] | null
}) {
  const camera = useThree((state) => state.camera)
  // Dar/dik alanlarda (yan yana, tablet, telefon) kafa yatayda da sığsın: kamera en-boy oranına göre geri çekilir.
  const aspect = useThree((state) => state.size.width / Math.max(1, state.size.height))
  const fit = aspect < 0.95 ? Math.min(2.2, 0.95 / aspect) : 1
  const [tx, ty, tz] = view === 'bottom' && noseTarget ? noseTarget : ORIGIN
  const [x, y, z] = VIEW_CAMERAS[view].map((value) => value * fit) as [number, number, number]

  useEffect(() => {
    camera.position.set(tx + x, ty + y, tz + z)
    camera.lookAt(tx, ty, tz)
    camera.updateProjectionMatrix()
  }, [camera, x, y, z, tx, ty, tz])

  return <OrbitControls makeDefault target={[tx, ty, tz]} enableDamping enabled={enabled} />
}

function ViewerContents({
  modelUrl,
  regions,
  values,
  view,
  controlsEnabled,
  showMeasurements,
  showDifference,
  sceneRef,
  dimensionElements,
  onCapability,
  onStatus,
}: {
  modelUrl: string
  regions: NoseRegions | null
  values: Record<string, number>
  view: NoseView
  controlsEnabled: boolean
  showMeasurements: boolean
  showDifference: boolean
  sceneRef: { current: Object3D | null }
  dimensionElements: MutableRefObject<DimensionElements>
  onCapability?: (canEdit: boolean, issue: string) => void
  onStatus: (status: ViewerStatus) => void
}) {
  const groupRef = useRef<Object3D | null>(null)
  const { scene: source } = useGLTF(modelUrl)
  const edit = useMemo(
    () => createSceneEdit(source, regions, values, showDifference),
    [source, regions, values, showDifference],
  )
  const callbackRef = useRef(onCapability)
  useEffect(() => {
    callbackRef.current = onCapability
  }, [onCapability])

  useEffect(() => {
    sceneRef.current = edit.scene
    callbackRef.current?.(edit.supported, edit.issue)
    onStatus({
      loaded: true,
      issue: edit.issue,
      lengthMm: measureMillimeters(edit.landmarks, 'nasion', 'pronasale'),
      widthMm: measureMillimeters(edit.landmarks, 'alare_l', 'alare_r'),
      tipAngleDeg: tipAngleDegrees(edit.landmarks),
      maxDisplacementMm: edit.maxDisplacementMm,
    })
    return () => {
      if (sceneRef.current === edit.scene) sceneRef.current = null
      window.setTimeout(() => {
        if (sceneRef.current === edit.scene) return
        edit.scene.traverse((object) => {
          if (!(object instanceof Mesh)) return
          object.geometry.dispose()
          const materials = Array.isArray(object.material) ? object.material : [object.material]
          materials.forEach((material) => material.dispose())
        })
      }, 0)
    }
  }, [edit, sceneRef, onStatus])

  // <Center> modeli sınırlayıcı kutu merkezine taşır; burun hedefi = pronasale − kutu merkezi.
  const [boxCenter, setBoxCenter] = useState<Vector3 | null>(null)
  const handleCentered = useCallback(({ center }: { center: Vector3 }) => {
    setBoxCenter((prev) => (prev && prev.distanceTo(center) < 1e-4 ? prev : center.clone()))
  }, [])
  const pronasale = edit.landmarks.pronasale
  const noseTarget = useMemo<[number, number, number] | null>(
    () => (pronasale && boxCenter
      ? [pronasale.x - boxCenter.x, pronasale.y - boxCenter.y, pronasale.z - boxCenter.z]
      : null),
    [pronasale, boxCenter],
  )
  return (
    <>
      <CameraPreset view={view} enabled={controlsEnabled} noseTarget={noseTarget} />
      {/* cacheKey + sabit onCentered: kutu yalnızca model değişince hesaplanır; burun düzenlemesi kafayı kaydırmaz. */}
      <Center
        cacheKey={source}
        onCentered={handleCentered}
      >
        <group ref={groupRef}>
          <primitive object={edit.scene} dispose={null} />
        </group>
      </Center>
      {showMeasurements && (
        <DimensionProjector landmarks={edit.landmarks} groupRef={groupRef} elements={dimensionElements} />
      )}
    </>
  )
}

function getLine(
  landmarks: Record<string, Vector3>,
  start: string,
  end: string,
): [Vector3, Vector3] | null {
  const from = landmarks[start]
  const to = landmarks[end]
  return from && to ? [from, to] : null
}

function measureMillimeters(
  landmarks: Record<string, Vector3>,
  start: string,
  end: string,
): number | null {
  const line = getLine(landmarks, start, end)
  return line ? line[0].distanceTo(line[1]) * 1000 : null
}

function PlaceholderModel() {
  return (
    <Center>
      <mesh>
        <boxGeometry args={[0.1, 0.1, 0.1]} />
        <meshStandardMaterial color="#d9d2c4" />
      </mesh>
    </Center>
  )
}

interface BoundaryProps {
  children: ReactNode
}

interface BoundaryState {
  failed: boolean
}

class ViewerErrorBoundary extends Component<BoundaryProps, BoundaryState> {
  state: BoundaryState = { failed: false }

  static getDerivedStateFromError(): BoundaryState {
    return { failed: true }
  }

  render() {
    if (this.state.failed) {
      return <div className="viewer-error" role="alert">3D model yüklenemedi. GLB dosyasını ve sunucu bağlantısını kontrol edin.</div>
    }
    return this.props.children
  }
}

const Viewer = forwardRef<ViewerHandle, ViewerProps>(function Viewer(
  {
    modelUrl = null,
    placeholder = false,
    regions = null,
    values = EMPTY_VALUES,
    view = 'front',
    controlsEnabled = true,
    showMeasurements = false,
    showDifference = false,
    onCapability,
    onMeasurements,
  },
  ref,
) {
  const sceneRef = useRef<Object3D | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [status, setStatus] = useState<ViewerStatus>({
    loaded: false,
    issue: '',
    lengthMm: null,
    widthMm: null,
    tipAngleDeg: null,
    maxDisplacementMm: 0,
  })
  const dimensionElements = useRef<DimensionElements>({})
  useEffect(() => {
    if (status.loaded) onMeasurements?.({ lengthMm: status.lengthMm, tipAngleDeg: status.tipAngleDeg, widthMm: status.widthMm })
  }, [status.loaded, status.lengthMm, status.tipAngleDeg, status.widthMm, onMeasurements])

  useImperativeHandle(ref, () => ({
    getScene: () => sceneRef.current,
    capturePng: () => canvasRef.current?.toDataURL('image/png') ?? null,
  }))

  return (
    <ViewerErrorBoundary key={modelUrl ?? 'placeholder'}>
      <div className="viewer-root">
        <Canvas
          camera={{ position: VIEW_CAMERAS[view], fov: 35, near: 0.01, far: 10 }}
          gl={{ antialias: true, alpha: true, preserveDrawingBuffer: true, toneMapping: NoToneMapping }}
          onCreated={({ gl }) => {
            canvasRef.current = gl.domElement
          }}
        >
          {/* Arka plan yok: tuval saydam, arkadaki milimetrik kâğıt (CSS) görünür. */}
          {/* Ton eşleme yok: dokunun fotoğraf renkleri korunur; yumuşak ışık (pürüzlülük 1, metalik 0). */}
          <hemisphereLight args={['#ffffff', '#efe9cc', 1.6]} />
          <directionalLight position={[0, 0.4, 1]} intensity={0.9} />
          <Suspense fallback={null}>
            {placeholder ? (
              <>
                <PlaceholderModel />
                <CameraPreset view={view} enabled={controlsEnabled} />
              </>
            ) : modelUrl ? (
              <ViewerContents
                modelUrl={modelUrl}
                regions={regions}
                values={values}
                view={view}
                controlsEnabled={controlsEnabled}
                showMeasurements={showMeasurements}
                showDifference={showDifference}
                sceneRef={sceneRef}
                dimensionElements={dimensionElements}
                onCapability={onCapability}
                onStatus={setStatus}
              />
            ) : null}
          </Suspense>
        </Canvas>
        {placeholder && <span className="viewer-placeholder-label">Örnek önizleme · gerçek model değildir</span>}
        {!placeholder && modelUrl && !status.loaded && (
          <div className="viewer-loading" role="status">3D model yükleniyor…</div>
        )}
        {!placeholder && status.issue && <div className="viewer-capability" role="status">{status.issue}</div>}
        {showMeasurements && !placeholder && status.loaded && (
          <DimensionSvg
            values={{ lengthMm: status.lengthMm, tipAngleDeg: status.tipAngleDeg, widthMm: status.widthMm }}
            elements={dimensionElements}
          />
        )}
        {showDifference && status.maxDisplacementMm > 0 && (
          <div className="difference-legend">
            <span>Fark haritası</span>
            <span className="num">0</span>
            <i aria-hidden="true" />
            <span className="num">{formatMm(status.maxDisplacementMm)}</span>
          </div>
        )}
      </div>
    </ViewerErrorBoundary>
  )
})

export default Viewer
