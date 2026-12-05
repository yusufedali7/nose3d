/*
 * Ana sayfanın ince çizgi teknik çizimleri. Gerçek kişi yüzü yok; tüm figürler elle çizilmiş şematik
 * profillerdir. Ölçü değerleri temsilidir (modelden okunmaz).
 */

type NoseVariant = 'before' | 'after'

// Sağa bakan profil: ense → kafatası → alın → (burun) → dudaklar → çene → boyun.
const HEAD_START =
  'M150 470 C140 420 120 390 112 340 C95 260 105 160 160 100 C205 52 280 45 325 90 ' +
  'C348 115 352 160 350 200 C350 212 354 220 348 232'
const NOSE: Record<NoseVariant, string> = {
  // Hafif kemerli sırt, aşağı bakan uç
  before: 'C366 244 380 256 382 272 C386 290 398 304 394 316 C390 324 380 324 372 322 L358 322',
  // Düz sırt, biraz kalkık uç
  after: 'C360 252 372 272 382 290 C388 300 391 307 387 314 C383 320 374 320 366 320 L358 322',
}
const HEAD_END =
  'C362 332 366 340 366 348 C366 356 358 358 360 364 C364 370 362 378 356 384 ' +
  'C362 398 362 414 350 424 C336 434 312 434 300 434 C296 446 294 458 292 470'

const EAR = 'M206 228 C188 222 176 240 179 266 C182 290 196 302 208 294 M198 244 C190 248 190 268 198 276'
const EYE = 'M316 214 C324 209 333 210 338 215'
const BROW = 'M312 198 C322 192 334 192 342 197'
const MOUTH = 'M357 364 L347 365'
const NOSTRIL = 'M352 310 C358 306 366 308 368 314'

export function profilePath(variant: NoseVariant = 'before') {
  return `${HEAD_START} ${NOSE[variant]} ${HEAD_END}`
}

function ProfileLines({ variant = 'before', draw = false }: { variant?: NoseVariant; draw?: boolean }) {
  const cls = draw ? 'ink-line draw' : 'ink-line'
  return (
    <g>
      <path className={cls} d={profilePath(variant)} pathLength={1} />
      {[EAR, EYE, BROW, MOUTH, NOSTRIL].map((d, index) => (
        <path key={index} className={`${cls} thin`} d={d} pathLength={1} style={{ animationDelay: `${0.9 + index * 0.08}s` }} />
      ))}
    </g>
  )
}

function Arrowheads({ id }: { id: string }) {
  return (
    <defs>
      <marker id={`${id}-a`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M0 1.5 L10 5 L0 8.5 z" fill="var(--lp-red)" />
      </marker>
    </defs>
  )
}

/** Giriş çizimi: profil, burun uzunluğu ölçüsü ve burun–dudak açısı yayı, köşede antet kutusu. */
export function HeroDrawing() {
  return (
    <svg className="lp-drawing" viewBox="40 20 480 480" role="img" aria-label="Sağ profil teknik çizimi: burun uzunluğu 46,2 mm, burun–dudak açısı 102°">
      <Arrowheads id="hero" />
      <ProfileLines draw />
      {/* Burun uzunluğu: nasion → uç, profile paralel ötelenmiş */}
      <g className="red-line draw-late">
        <path d="M352 230 L373 219 M394 312 L415 301" className="ext" pathLength={1} />
        <path d="M371 220 L413 302" markerStart="url(#hero-a)" markerEnd="url(#hero-a)" pathLength={1} />
      </g>
      <text className="dim-text fade-late" x="420" y="252">46,2 mm</text>
      {/* Burun–dudak açısı */}
      <g className="red-line draw-late">
        <path d="M358 322 L400 306 M358 322 L368 356" className="ext" pathLength={1} />
        <path d="M383.6 312.4 A27 27 0 0 1 366 347.8" pathLength={1} />
      </g>
      <text className="dim-text fade-late" x="392" y="352">102°</text>
      {/* Antet kutusu */}
      <g className="title-box fade-late">
        <rect x="276" y="456" width="238" height="36" />
        <line x1="344" y1="456" x2="344" y2="492" />
        <line x1="436" y1="456" x2="436" y2="492" />
        <text x="310" y="478" textAnchor="middle">Şekil 1</text>
        <text x="390" y="478" textAnchor="middle">Sağ profil</text>
        <text x="475" y="478" textAnchor="middle">Ölçek 1:1</text>
      </g>
    </svg>
  )
}

/** Ölçümler bölümü: aynı profil üzerinde dört ölçü. */
export function MeasureDrawing() {
  return (
    <svg className="lp-drawing" viewBox="60 40 440 440" role="img" aria-label="Profil üzerinde dört ölçü: alın–burun açısı, burun–dudak açısı, uç çıkıklığı, burun uzunluğu">
      <Arrowheads id="measure" />
      <ProfileLines />
      {/* A · Alın–burun açısı (nasion) */}
      <g className="red-line">
        <path className="ext" d="M348 232 L351 176 M348 232 L372 276" />
        <path d="M349.6 204 A28 28 0 0 1 361.4 256.6" />
      </g>
      <text className="dim-text" x="356" y="186">A</text>
      {/* B · Burun–dudak açısı (subnazale) */}
      <g className="red-line">
        <path className="ext" d="M358 322 L400 306 M358 322 L368 356" />
        <path d="M381 313.2 A24 24 0 0 1 365 344.9" />
      </g>
      <text className="dim-text" x="384" y="346">B</text>
      {/* C · Uç çıkıklığı: kanat kökünden uca yatay */}
      <g className="red-line">
        <path className="ext" d="M340 306 L340 372 M392 312 L392 372" />
        <path d="M340 364 L392 364" markerStart="url(#measure-a)" markerEnd="url(#measure-a)" />
      </g>
      <text className="dim-text" x="358" y="384">C</text>
      {/* D · Burun uzunluğu */}
      <g className="red-line">
        <path className="ext" d="M352 230 L373 219 M394 312 L415 301" />
        <path d="M371 220 L413 302" markerStart="url(#measure-a)" markerEnd="url(#measure-a)" />
      </g>
      <text className="dim-text" x="420" y="258">D</text>
    </svg>
  )
}

/** Öncesi/sonrası perdesi için tek profil katmanı. */
export function CompareDrawing({ variant }: { variant: NoseVariant }) {
  return (
    <svg className="lp-drawing" viewBox="40 30 660 460" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
      <ProfileLines variant={variant} />
      {variant === 'after' && <path className="ghost-line" d={profilePath('before')} />}
    </svg>
  )
}

/** Adım 01: üç poz (önden, sağ 45°, sol 45°). */
export function StepPhotos() {
  return (
    <svg viewBox="0 0 240 140" aria-hidden="true">
      {[
        { x: 40, label: 'Sol 45°', turn: -1 },
        { x: 120, label: 'Ön', turn: 0 },
        { x: 200, label: 'Sağ 45°', turn: 1 },
      ].map(({ x, label, turn }) => (
        <g key={label}>
          <rect className="frame" x={x - 32} y="14" width="64" height="92" rx="6" />
          <ellipse className="ink-line" cx={x} cy="58" rx="19" ry="25" />
          <path className="ink-line thin" d={`M${x + turn * 7 - 2} 52 L${x + turn * 11} 64 L${x + turn * 7 - 3} 66`} />
          <path className="ink-line thin" d={`M${x + turn * 4 - 6} 74 L${x + turn * 4 + 6} 74`} />
          <text className="small-text" x={x} y="126" textAnchor="middle">{label}</text>
        </g>
      ))}
    </svg>
  )
}

/** Adım 02: yüz noktaları ve şablon ağı. */
export function StepModel() {
  const rows = [36, 52, 68, 84, 100]
  const cols = [92, 106, 120, 134, 148]
  return (
    <svg viewBox="0 0 240 140" aria-hidden="true">
      <ellipse className="ink-line" cx="120" cy="68" rx="40" ry="52" />
      {rows.map((y) => <path key={`r${y}`} className="mesh" d={`M84 ${y} Q120 ${y + 6} 156 ${y}`} />)}
      {cols.map((x) => <path key={`c${x}`} className="mesh" d={`M${x} 20 Q${x + (x - 120) * 0.3} 68 ${x} 116`} />)}
      {[[104, 56], [136, 56], [120, 72], [110, 90], [130, 90], [120, 100], [120, 44]].map(([x, y]) => (
        <circle key={`${x}-${y}`} className="point" cx={x} cy={y} r="2.6" />
      ))}
    </svg>
  )
}

/** Adım 03: kaydırıcı ve burun ucunun önce/sonra hâli. */
export function StepEdit() {
  return (
    <svg viewBox="0 0 240 140" aria-hidden="true">
      <path className="ghost-line" d="M40 20 C56 42 66 58 74 76 C80 90 84 96 80 104 C76 110 66 110 58 108" />
      <path className="ink-line" d="M40 20 C54 44 64 60 72 74 C78 84 80 92 76 98 C72 104 64 104 58 108" />
      <line className="rule" x1="120" y1="64" x2="216" y2="64" />
      {Array.from({ length: 13 }, (_, i) => (
        <line key={i} className="rule" x1={120 + i * 8} y1="64" x2={120 + i * 8} y2={i % 4 === 0 ? 72 : 68} />
      ))}
      <circle className="knob" cx="152" cy="64" r="7" />
      <text className="small-text mono" x="168" y="44" textAnchor="middle">−2,0 mm</text>
    </svg>
  )
}

/** Adımlar arasındaki kesikli ok. */
export function DashedArrow() {
  return (
    <svg className="lp-step-arrow" viewBox="0 0 48 16" aria-hidden="true">
      <path d="M2 8 H40" />
      <path d="M36 3 L44 8 L36 13" className="head" />
    </svg>
  )
}
