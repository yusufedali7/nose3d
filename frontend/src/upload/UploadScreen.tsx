import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent, FormEvent } from 'react'
import './upload.css'
import type { CheckIssue, CheckIssueCode, CheckResponse, CheckView, ReconstructResult } from './types'

type FieldName = 'front' | 'right45' | 'left45' | 'right90' | 'left90' | 'video'
type FieldKind = 'image' | 'video'
type ViewName = Exclude<FieldName, 'video'>
type Status = 'idle' | 'uploading' | 'processing' | 'complete' | 'error'
type CheckStatus = 'idle' | 'checking' | 'complete' | 'error'

interface UploadField {
  name: FieldName
  label: string
  required: boolean
  kind: FieldKind
  view?: ViewName
}

interface UploadScreenProps {
  onModelReady: (result: ReconstructResult) => void
}

const FIELDS: UploadField[] = [
  { name: 'front', label: 'Ön', required: true, kind: 'image', view: 'front' },
  { name: 'right45', label: 'Sağ 45°', required: true, kind: 'image', view: 'right45' },
  { name: 'left45', label: 'Sol 45°', required: true, kind: 'image', view: 'left45' },
  { name: 'right90', label: 'Sağ 90°', required: false, kind: 'image', view: 'right90' },
  { name: 'left90', label: 'Sol 90°', required: false, kind: 'image', view: 'left90' },
  { name: 'video', label: 'Video', required: false, kind: 'video' },
]

const STEP_LABELS: Record<string, string> = {
  check: 'Kontrol',
  landmarks: 'Yüz noktaları',
  fit: 'Model uyumu',
  nose: 'Burun iyileştirme',
  texture: 'Doku',
  export: 'Dışa aktarma',
}

const CHECK_CODES: CheckIssueCode[] = ['NO_FACE', 'BLUR', 'POSE', 'DARK', 'SMALL_FACE']
const CHECK_VIEWS: CheckView[] = ['front', 'right45', 'left45', 'right90', 'left90', 'video']
const CHECK_CODE_SET = new Set<string>(CHECK_CODES)
const CHECK_VIEW_SET = new Set<string>(CHECK_VIEWS)
const CHECK_VIEW_LABELS: Record<CheckView, string> = {
  front: 'Ön',
  right45: 'Sağ 45°',
  left45: 'Sol 45°',
  right90: 'Sağ 90°',
  left90: 'Sol 90°',
  video: 'Video',
}
const MOCK_ISSUE_MESSAGES: Record<CheckIssueCode, string> = {
  NO_FACE: 'Yüz algılanmadı. Yüzünüzü kadraja alın.',
  BLUR: 'Fotoğraf bulanık. Telefonu sabit tutup yeniden çekin.',
  POSE: 'Başınız istenen yönde değil. Kendi sağınıza veya solunuza dönün.',
  DARK: 'Fotoğraf çok karanlık ya da çok aydınlık. Işığı düzeltip yeniden çekin.',
  SMALL_FACE: 'Yüz kadrajda çok küçük. Kameraya biraz yaklaşın.',
}
const MOCK_MODE = import.meta.env.VITE_USE_MOCK === '1'
/** 90° profil fotoğrafları isteğe bağlı; bunlar için kontrol uyarısı gösterilmez. */
const SILENT_CHECK_VIEWS = new Set<CheckView>(['right90', 'left90'])
const visibleIssues = (issues: CheckIssue[]) => issues.filter((issue) => !SILENT_CHECK_VIEWS.has(issue.view))

const MOCK_RESULT: ReconstructResult = {
  model_id: '20261205-153000-ab12cd',
  glb_url: '/outputs/20261205-153000-ab12cd/head.glb',
  nose_regions_url: '/outputs/20261205-153000-ab12cd/nose_regions.json',
  elapsed_ms: 42000,
  steps_ms: { check: 300, landmarks: 900, fit: 25000, nose: 8000, texture: 6000, export: 1800 },
  warnings: [],
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isNumberRecord(value: unknown): value is Record<string, number> {
  return isRecord(value) && Object.values(value).every((duration) => typeof duration === 'number' && Number.isFinite(duration))
}

function parseResult(text: string): ReconstructResult | null {
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    return null
  }
  if (!isRecord(value)) return null
  if (
    typeof value.model_id !== 'string' ||
    typeof value.glb_url !== 'string' ||
    typeof value.nose_regions_url !== 'string' ||
    typeof value.elapsed_ms !== 'number' ||
    !Number.isFinite(value.elapsed_ms) ||
    !isNumberRecord(value.steps_ms) ||
    !Array.isArray(value.warnings) ||
    !value.warnings.every((warning) => typeof warning === 'string')
  ) {
    return null
  }

  return {
    model_id: value.model_id,
    glb_url: value.glb_url,
    nose_regions_url: value.nose_regions_url,
    elapsed_ms: value.elapsed_ms,
    steps_ms: value.steps_ms,
    warnings: value.warnings,
  }
}

function isIssueCode(value: unknown): value is CheckIssueCode {
  return typeof value === 'string' && CHECK_CODE_SET.has(value)
}

function isCheckView(value: unknown): value is CheckView {
  return typeof value === 'string' && CHECK_VIEW_SET.has(value)
}

function parseCheckResponse(text: string): CheckResponse | null {
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    return null
  }
  if (!isRecord(value) || typeof value.ok !== 'boolean' || !Array.isArray(value.issues)) return null

  const issues: CheckIssue[] = []
  for (const rawIssue of value.issues) {
    if (
      !isRecord(rawIssue) ||
      !isCheckView(rawIssue.view) ||
      !isIssueCode(rawIssue.code) ||
      typeof rawIssue.message_tr !== 'string'
    ) {
      return null
    }
    issues.push({
      view: rawIssue.view,
      code: rawIssue.code,
      message_tr: rawIssue.message_tr,
    })
  }
  return { ok: value.ok, issues }
}

function formatElapsed(totalSeconds: number): string {
  const minutes = Math.floor(totalSeconds / 60)
    .toString()
    .padStart(2, '0')
  const seconds = Math.floor(totalSeconds % 60)
    .toString()
    .padStart(2, '0')
  return `${minutes}:${seconds}`
}

function formatMilliseconds(value: number): string {
  return `${new Intl.NumberFormat('tr-TR').format(value)} ms`
}

function isAllowedFile(file: File, kind: FieldKind): boolean {
  const name = file.name.toLowerCase()
  if (kind === 'video') {
    return file.type === 'video/mp4' || name.endsWith('.mp4')
  }
  return (
    file.type === 'image/jpeg' ||
    file.type === 'image/png' ||
    /\.(jpe?g|png)$/.test(name)
  )
}

function PoseIcon({ view }: { view: ViewName }) {
  const isFront = view === 'front'
  const facesViewerLeft = view === 'left45' || view === 'left90'
  const isProfile = view === 'right90' || view === 'left90'
  const description = isFront
    ? 'Önden görünüş'
    : facesViewerLeft
      ? 'Gönüllü kendi sağına döner; sol yanağı kameraya görünür'
      : 'Gönüllü kendi soluna döner; sağ yanağı kameraya görünür'
  const facePath = isFront
    ? 'M25 14 C14 14 12 23 14 34 C16 45 21 51 25 51 C29 51 34 45 36 34 C38 23 36 14 25 14Z'
    : facesViewerLeft
      ? 'M29 14 C18 14 13 23 15 34 C17 45 22 51 27 51 C31 51 34 45 35 38 L29 35 L35 32 C36 20 34 14 29 14Z'
      : 'M21 14 C32 14 37 23 35 34 C33 45 28 51 23 51 C19 51 16 45 15 38 L21 35 L15 32 C14 20 16 14 21 14Z'
  const arrowPath = facesViewerLeft ? 'M44 21 H34 M38 16 L33 21 L38 26' : 'M6 21 H16 M12 16 L17 21 L12 26'

  return (
    <svg className="pose-icon" viewBox="0 0 50 60" role="img" aria-label={description}>
      <title>{description}</title>
      {!isFront && <path d={arrowPath} fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" />}
      <path d="M11 57 C13 47 37 47 39 57" fill="none" stroke="currentColor" strokeWidth="1.1" />
      <path d={facePath} fill="none" stroke="currentColor" strokeWidth="1.1" />
      {!isProfile && (
        <>
          <path d={facesViewerLeft ? 'M21 29 h2 M29 29 h2' : 'M19 29 h2 M27 29 h2'} stroke="currentColor" strokeLinecap="round" strokeWidth="1.5" />
          <path d={facesViewerLeft ? 'M25 31 l-2 5 h3' : 'M25 31 l2 5 h-3'} fill="none" stroke="currentColor" strokeLinejoin="round" strokeWidth="1.3" />
        </>
      )}
      {isFront && <path d="M22 41 Q25 43 28 41" fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.3" />}
    </svg>
  )
}

interface FieldCardProps {
  field: UploadField
  file: File | null
  disabled: boolean
  issues: CheckIssue[]
  checkStatus: CheckStatus
  onSelect: (file: File | null) => boolean
}

function FieldCard({ field, file, disabled, issues, checkStatus, onSelect }: FieldCardProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const previewUrlRef = useRef<string | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    }
  }, [])

  const accept = field.kind === 'video' ? 'video/mp4,.mp4' : 'image/jpeg,image/png,.jpg,.jpeg,.png'
  const badgeLabel = issues.length
    ? 'Uyarı'
    : checkStatus === 'checking' && file
      ? 'Kontrol ediliyor'
      : checkStatus === 'complete' && file
        ? 'Uygun'
        : checkStatus === 'error' && file
          ? 'Kontrol edilemedi'
          : file
            ? 'Kontrol bekleniyor'
            : field.required
              ? 'Gerekli'
              : 'İsteğe bağlı'
  const badgeClass = issues.length
    ? 'check-badge-warning'
    : checkStatus === 'complete' && file
      ? 'check-badge-good'
      : 'check-badge-neutral'

  function selectFile(file: File | null) {
    if (!onSelect(file)) return
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = file ? URL.createObjectURL(file) : null
    setPreviewUrl(previewUrlRef.current)
  }

  function chooseFile(event: ChangeEvent<HTMLInputElement>) {
    selectFile(event.currentTarget.files?.[0] ?? null)
    event.currentTarget.value = ''
  }

  function dropFile(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragging(false)
    selectFile(event.dataTransfer.files[0] ?? null)
  }

  return (
    <section className={`upload-card${field.required ? '' : ' is-optional'}${isDragging ? ' is-dragging' : ''}`}>
      <header className="upload-card-header">
        {field.view && <PoseIcon view={field.view} />}
        <div>
          <h3>{field.label}</h3>
          <div className="upload-card-badges">
            <span className={field.required ? 'field-required' : 'field-optional'}>
              {field.required ? 'Zorunlu' : 'İsteğe bağlı'}
            </span>
            <span className={`check-badge ${badgeClass}`}>{badgeLabel}</span>
          </div>
        </div>
      </header>
      <input
        ref={inputRef}
        className="visually-hidden"
        type="file"
        accept={accept}
        disabled={disabled}
        aria-label={`${field.label} dosyası seç`}
        onChange={chooseFile}
      />
      <div
        className="upload-dropzone"
        onDragEnter={(event) => {
          event.preventDefault()
          setIsDragging(true)
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setIsDragging(false)
        }}
        onDrop={dropFile}
      >
        {file && previewUrl ? (
          <div className="file-preview">
            {field.kind === 'video' ? (
              <video src={previewUrl} controls aria-label="Seçilen video önizlemesi" />
            ) : (
              <img src={previewUrl} alt={`${field.label} fotoğrafı önizlemesi`} />
            )}
            <span className="file-name" title={file.name}>{file.name}</span>
          </div>
        ) : (
          <p>Dosyayı buraya sürükleyin veya seçin</p>
        )}
        <div className="file-actions">
          <button type="button" className="button button-secondary" disabled={disabled} onClick={() => inputRef.current?.click()}>
            {file ? 'Değiştir' : 'Dosya seç'}
          </button>
          {file && (
            <button type="button" className="button button-quiet" disabled={disabled} onClick={() => selectFile(null)}>
              Kaldır
            </button>
          )}
        </div>
      </div>
      {issues.map((issue, index) => (
        <p className="upload-warning" role="status" key={`${issue.code}-${index}`}>{issue.message_tr}</p>
      ))}
    </section>
  )
}

export default function UploadScreen({ onModelReady }: UploadScreenProps) {
  const [files, setFiles] = useState<Record<FieldName, File | null>>({
    front: null,
    right45: null,
    left45: null,
    right90: null,
    left90: null,
    video: null,
  })
  const [status, setStatus] = useState<Status>('idle')
  const [progress, setProgress] = useState(0)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [errorMessage, setErrorMessage] = useState('')
  const [result, setResult] = useState<ReconstructResult | null>(null)
  const [checkIssues, setCheckIssues] = useState<CheckIssue[]>([])
  const [checkStatus, setCheckStatus] = useState<CheckStatus>('idle')
  const [checkError, setCheckError] = useState('')
  const [mockIssueCode, setMockIssueCode] = useState<CheckIssueCode | ''>('')
  const [mockIssueView, setMockIssueView] = useState<CheckView>('front')
  const startedAt = useRef<number | null>(null)
  const activeRequest = useRef<XMLHttpRequest | null>(null)
  const checkRequest = useRef<XMLHttpRequest | null>(null)
  const mockCheckTimer = useRef<number | null>(null)
  const checkSequence = useRef(0)
  const isWorking = status === 'uploading' || status === 'processing'
  const requiredFilesSelected = Boolean(files.front && files.right45 && files.left45)

  useEffect(() => {
    if (!isWorking) return
    const updateElapsed = () => {
      if (startedAt.current !== null) {
        setElapsedSeconds(Math.floor((Date.now() - startedAt.current) / 1000))
      }
    }
    updateElapsed()
    const timerId = window.setInterval(updateElapsed, 1000)
    return () => window.clearInterval(timerId)
  }, [isWorking])

  useEffect(
    () => () => {
      activeRequest.current?.abort()
      checkRequest.current?.abort()
      if (mockCheckTimer.current !== null) window.clearTimeout(mockCheckTimer.current)
    },
    [],
  )

  function cancelCheck() {
    checkSequence.current += 1
    const request = checkRequest.current
    checkRequest.current = null
    request?.abort()
    if (mockCheckTimer.current !== null) {
      window.clearTimeout(mockCheckTimer.current)
      mockCheckTimer.current = null
    }
  }

  function runCheck(
    selectedFiles: Record<FieldName, File | null>,
    issueCode: CheckIssueCode | '' = mockIssueCode,
    issueView: CheckView = mockIssueView,
  ) {
    if (!selectedFiles.front || !selectedFiles.right45 || !selectedFiles.left45) {
      cancelCheck()
      setCheckIssues([])
      setCheckStatus('idle')
      setCheckError('')
      return
    }

    cancelCheck()
    const sequence = ++checkSequence.current
    setCheckIssues([])
    setCheckError('')
    setCheckStatus('checking')

    if (MOCK_MODE) {
      mockCheckTimer.current = window.setTimeout(() => {
        if (sequence !== checkSequence.current) return
        mockCheckTimer.current = null
        const issues: CheckIssue[] = issueCode
          ? [{
              view: issueView,
              code: issueCode,
              message_tr: `${CHECK_VIEW_LABELS[issueView]}: ${MOCK_ISSUE_MESSAGES[issueCode]}`,
            }]
          : []
        setCheckIssues(visibleIssues(issues))
        setCheckStatus('complete')
      }, 250)
      return
    }

    const formData = new FormData()
    FIELDS.forEach(({ name }) => {
      const file = selectedFiles[name]
      if (file) formData.append(name, file)
    })

    const apiBase = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')
    const request = new XMLHttpRequest()
    checkRequest.current = request
    request.open('POST', `${apiBase}/check`)
    request.timeout = 30000
    request.onload = () => {
      if (sequence !== checkSequence.current) return
      if (checkRequest.current === request) checkRequest.current = null
      if (request.status < 200 || request.status >= 300) {
        setCheckError('Fotoğraf kontrolü yapılamadı. Backend bağlantısını kontrol edin.')
        setCheckStatus('error')
        return
      }
      const response = parseCheckResponse(request.responseText)
      if (!response) {
        setCheckError('Fotoğraf kontrolünden geçerli bir yanıt alınamadı.')
        setCheckStatus('error')
        return
      }
      setCheckIssues(visibleIssues(response.issues))
      setCheckStatus('complete')
    }
    request.onerror = () => {
      if (sequence !== checkSequence.current) return
      if (checkRequest.current === request) checkRequest.current = null
      setCheckError('Fotoğraf kontrolü yapılamadı. Backend’in çalıştığını kontrol edin.')
      setCheckStatus('error')
    }
    request.ontimeout = () => {
      if (sequence !== checkSequence.current) return
      if (checkRequest.current === request) checkRequest.current = null
      setCheckError('Fotoğraf kontrolü zaman aşımına uğradı. Tekrar deneyin.')
      setCheckStatus('error')
    }
    request.onabort = () => {
      if (checkRequest.current === request) checkRequest.current = null
    }
    request.send(formData)
  }

  function selectFile(name: FieldName, kind: FieldKind, file: File | null): boolean {
    if (file && !isAllowedFile(file, kind)) {
      setErrorMessage(kind === 'video' ? 'Video için MP4 dosyası seçin.' : 'Fotoğraf için JPG veya PNG dosyası seçin.')
      return false
    }
    setErrorMessage('')
    const nextFiles = { ...files, [name]: file }
    setFiles(nextFiles)
    setCheckIssues([])
    setCheckError('')
    runCheck(nextFiles)
    return true
  }

  function changeMockIssueCode(event: ChangeEvent<HTMLSelectElement>) {
    const value = event.currentTarget.value
    const code = CHECK_CODES.find((candidate) => candidate === value) ?? ''
    setMockIssueCode(code)
    runCheck(files, code, mockIssueView)
  }

  function changeMockIssueView(event: ChangeEvent<HTMLSelectElement>) {
    const value = CHECK_VIEWS.find((candidate) => candidate === event.currentTarget.value) ?? 'front'
    setMockIssueView(value)
    runCheck(files, mockIssueCode, value)
  }

  function finishWithResult(nextResult: ReconstructResult) {
    setResult(nextResult)
    setStatus('complete')
    onModelReady(nextResult)
  }

  function runMock() {
    setStatus('uploading')
    setProgress(0)
    window.setTimeout(() => {
      setProgress(100)
      setStatus('processing')
      window.setTimeout(() => finishWithResult(MOCK_RESULT), 2650)
    }, 350)
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!requiredFilesSelected) return
    if (checkIssues.length > 0 && !window.confirm('Uyarılar var, yine de devam edilsin mi?')) return

    setErrorMessage('')
    setResult(null)
    setElapsedSeconds(0)
    setProgress(0)
    startedAt.current = Date.now()

    if (MOCK_MODE) {
      runMock()
      return
    }

    setStatus('uploading')
    const formData = new FormData()
    FIELDS.forEach(({ name }) => {
      const file = files[name]
      if (file) formData.append(name, file)
    })

    const apiBase = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')
    const request = new XMLHttpRequest()
    activeRequest.current = request
    request.open('POST', `${apiBase}/reconstruct`)
    request.timeout = 180000
    request.upload.onprogress = (uploadEvent) => {
      if (uploadEvent.lengthComputable) {
        setProgress(Math.round((uploadEvent.loaded / uploadEvent.total) * 100))
      }
    }
    request.upload.onload = () => {
      setProgress(100)
      setStatus('processing')
    }
    request.onload = () => {
      activeRequest.current = null
      if (request.status < 200 || request.status >= 300) {
        setErrorMessage(
          request.status === 422
            ? 'Gerekli fotoğraflar eksik veya geçersiz. Seçimleri kontrol edip tekrar deneyin.'
            : request.status >= 500
              ? 'Sunucuda bir sorun oluştu. Biraz sonra tekrar deneyin.'
              : 'İstek tamamlanamadı. Seçimleri kontrol edip tekrar deneyin.',
        )
        setStatus('error')
        return
      }
      const nextResult = parseResult(request.responseText)
      if (!nextResult) {
        setErrorMessage('Sunucudan beklenen model bilgisi alınamadı.')
        setStatus('error')
        return
      }
      finishWithResult(nextResult)
    }
    request.onerror = () => {
      activeRequest.current = null
      setErrorMessage('Sunucuya bağlanılamadı. Backend’in çalıştığını kontrol edin.')
      setStatus('error')
    }
    request.ontimeout = () => {
      activeRequest.current = null
      setErrorMessage('İşlem zaman aşımına uğradı. Tekrar deneyin.')
      setStatus('error')
    }
    request.onabort = () => {
      activeRequest.current = null
    }
    request.send(formData)
  }

  return (
    <div className="upload-screen">
      <div className="upload-intro">
        <span className="upload-eyebrow">3D burun simülasyonu</span>
        <h1>Fotoğraflarınızdan,<br />kişiye özel burun.</h1>
        <p>Ön ve çapraz fotoğraflarınızdan dokulu 3D yüz modeli oluşturun; isterseniz profil ve video da ekleyin. Burun değişikliklerini milimetre ve derece olarak görün.</p>
      </div>
      {MOCK_MODE && (
        <div className="mock-check-controls">
          <strong>Mock fotoğraf kontrolü</strong>
          <label>
            Deneme sorunu
            <select value={mockIssueCode} onChange={changeMockIssueCode}>
              <option value="">Sorun yok</option>
              {CHECK_CODES.map((code) => <option key={code} value={code}>{code}</option>)}
            </select>
          </label>
          <label>
            Görünüm
            <select value={mockIssueView} onChange={changeMockIssueView}>
              {CHECK_VIEWS.map((view) => <option key={view} value={view}>{CHECK_VIEW_LABELS[view]}</option>)}
            </select>
          </label>
        </div>
      )}
      <form onSubmit={submit}>
        <div className="upload-grid">
          {FIELDS.map((field) => (
            <FieldCard
              key={field.name}
              field={field}
              file={files[field.name]}
              disabled={isWorking}
              issues={checkIssues.filter((issue) => issue.view === field.name)}
              checkStatus={checkStatus}
              onSelect={(file) => selectFile(field.name, field.kind, file)}
            />
          ))}
        </div>
        {checkError && <p className="check-error" role="status">{checkError}</p>}
        {errorMessage && <p className="upload-error" role="alert">{errorMessage}</p>}
        {isWorking && (
          <div className="upload-progress">
            <div className="progress-heading">
              <strong>{status === 'uploading' ? `Yükleniyor %${progress}` : 'İşleniyor'}</strong>
              <span>Geçen süre {formatElapsed(elapsedSeconds)}</span>
            </div>
            <div
              className="progress-track"
              role="progressbar"
              aria-label="Yükleme ilerlemesi"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progress}
            >
              <span style={{ width: `${progress}%` }} />
            </div>
          </div>
        )}
        {status === 'complete' && result && (
          <div className="upload-result" role="status">
            <strong>Model hazır</strong>
            <span>Sunucu süresi: {formatMilliseconds(result.elapsed_ms)}</span>
            <div className="step-times">
              {Object.entries(result.steps_ms).map(([step, duration]) => (
                <span key={step}>{STEP_LABELS[step] ?? step}: {formatMilliseconds(duration)}</span>
              ))}
            </div>
          </div>
        )}
        <button className="button button-primary submit-button" type="submit" disabled={!requiredFilesSelected || isWorking}>
          {isWorking ? 'Lütfen bekleyin…' : 'Modeli oluştur'}
        </button>
        <ul className="upload-facts" aria-label="Özellikler">
          <li><strong>mm ve derece</strong><span>modelden ölçülen değerler</span></li>
          <li><strong>Öncesi · Sonrası</strong><span>yan yana ve perde</span></li>
        </ul>
      </form>
    </div>
  )
}
