/**
 * Vaka kartındaki şematik çizim: kesikli = öncesi, düz = sonrası.
 * Gerçek yüz/fotoğraf DEĞİL; değerlerden üretilen temsilî çizgi.
 * Fark küçük kartta seçilsin diye ölçek abartılıdır (1 mm ≈ 3 birim, 1° ≈ 0,9 birim).
 */
import type { CaseSketch as SketchKind } from './demoCases'

const MM = 3
const DEG = 0.9

type Values = Record<string, number>
const v = (values: Values, id: string) => values[id] ?? 0

/** Sağa bakan yan profil: alın → burun kökü → sırt → uç → kolumella → dudak → çene. */
function profilePath(values: Values): string {
  const radix = v(values, 'radix')
  const nx = 52 + radix * MM * 0.6
  const ny = 50
  const length = v(values, 'nose_length')
  const rotation = v(values, 'tip_rotation')
  const projection = v(values, 'tip_projection')
  // Burun ucu: uzunluk aşağı-ileri, çıkıklık ileri, kalkıklık yukarı
  const tx = nx + 30 + projection * MM + length * MM * 0.45
  const ty = ny + 38 + length * MM * 0.9 - rotation * DEG
  // Kemer: sırtın ortasında dışa doğru tümsek (öncesinde hafif kemer var)
  const hump = 4 + v(values, 'dorsal_hump') * MM
  const mx = (nx + tx) / 2 + hump * 0.8
  const my = (ny + ty) / 2 - hump * 0.6
  const supratip = v(values, 'supratip') * MM * 0.5
  // Kolumella: uç kalkınca dudağa doğru açı artar
  const sx = nx + 12
  const sy = ny + 50
  const cx = tx - 4
  const cy = ty + 8 - rotation * DEG * 0.4 + v(values, 'columella') * MM * 0.5
  return [
    'M 40 4',
    `C 52 18 56 34 ${nx} ${ny}`,
    `Q ${mx} ${my} ${tx - 3 + supratip} ${ty - 6 - supratip}`,
    `Q ${tx + 3} ${ty - 2} ${tx} ${ty + 3}`,
    `Q ${cx} ${cy} ${sx} ${sy}`,
    `C ${sx + 8} ${sy + 4} ${sx + 10} ${sy + 12} ${sx + 6} ${sy + 18}`,
    `C ${sx + 8} ${sy + 22} ${sx + 6} ${sy + 28} ${sx + 2} ${sy + 32}`,
    `C ${sx - 2} ${sy + 40} ${sx} ${sy + 48} ${sx - 8} ${sy + 56}`,
  ].join(' ')
}

/** Önden burun: sırt çizgileri, kanatlar ve uç. */
function frontPaths(values: Values): string[] {
  const deviation = 10 * (1 - v(values, 'deviation') / 100)
  const dorsal = 12 + v(values, 'dorsal_width') * MM
  const tip = 16 + v(values, 'tip_width') * MM
  const base = 34 + v(values, 'alar_base_width') * MM
  const flare = 8 + v(values, 'alar_flare') * MM
  const cx = 60
  const top = 36
  const bottom = 100
  const mid = (top + bottom) / 2
  const left = `M ${cx - dorsal / 2} ${top} Q ${cx - dorsal / 2 + deviation} ${mid} ${cx - tip / 2 - 2} ${bottom - 10}`
  const right = `M ${cx + dorsal / 2} ${top} Q ${cx + dorsal / 2 + deviation} ${mid} ${cx + tip / 2 + 2} ${bottom - 10}`
  const tipArc = `M ${cx - tip / 2 - 2} ${bottom - 10} Q ${cx} ${bottom + 2} ${cx + tip / 2 + 2} ${bottom - 10}`
  const alarL = `M ${cx - tip / 2 - 2} ${bottom - 6} C ${cx - base / 2 - flare} ${bottom - 12} ${cx - base / 2 - flare} ${bottom + 4} ${cx - base / 2 + 2} ${bottom + 2}`
  const alarR = `M ${cx + tip / 2 + 2} ${bottom - 6} C ${cx + base / 2 + flare} ${bottom - 12} ${cx + base / 2 + flare} ${bottom + 4} ${cx + base / 2 - 2} ${bottom + 2}`
  return [left, right, tipArc, alarL, alarR]
}

export default function CaseSketch({ kind, changes }: { kind: SketchKind; changes: Values }) {
  const label = kind === 'profile' ? 'Yan profil şeması: kesikli öncesi, düz sonrası' : 'Önden burun şeması: kesikli öncesi, düz sonrası'
  return (
    <svg className="case-sketch" viewBox="0 0 120 140" role="img" aria-label={label}>
      {kind === 'profile' ? (
        <>
          <path className="case-before" d={profilePath({})} />
          <path className="case-after" d={profilePath(changes)} />
          <circle className="case-eye" cx="44" cy="44" r="1.6" />
        </>
      ) : (
        <>
          <ellipse className="case-face" cx="60" cy="70" rx="44" ry="62" />
          <path className="case-eye-line" d="M 30 36 Q 38 32 46 36 M 74 36 Q 82 32 90 36" />
          {frontPaths({}).map((d, i) => <path key={`b${i}`} className="case-before" d={d} />)}
          {frontPaths(changes).map((d, i) => <path key={`a${i}`} className="case-after" d={d} />)}
          <path className="case-eye-line" d="M 46 118 Q 60 124 74 118" />
        </>
      )}
    </svg>
  )
}
