export interface ReconstructResult {
  model_id: string
  glb_url: string
  nose_regions_url: string
  elapsed_ms: number
  steps_ms: Record<string, number>
  warnings: string[]
}

export type CheckView = 'front' | 'right45' | 'left45' | 'right90' | 'left90' | 'video'
export type CheckIssueCode = 'NO_FACE' | 'BLUR' | 'POSE' | 'DARK' | 'SMALL_FACE'

export interface CheckIssue {
  view: CheckView
  code: CheckIssueCode
  message_tr: string
}

export interface CheckResponse {
  ok: boolean
  issues: CheckIssue[]
}
