import { describe, expect, it } from 'vitest'
import { DEMO_CASES, parseCases } from './demoCases'
import casesJson from '../../public/cases.json'

describe('cases.json', () => {
  it('public/cases.json yedek listeyle aynı ve hepsi geçerli', () => {
    expect(parseCases(casesJson)).toEqual(DEMO_CASES)
  })

  it('bilinmeyen araç, sayı olmayan değer ve eksik alan atılır', () => {
    const raw = {
      cases: [
        { id: 'a', title: 'A', summary: 's', sketch: 'profile', changes: { dorsal_hump: -2 } },
        { id: 'b', title: 'B', summary: 's', sketch: 'profile', changes: { yok_boyle_arac: 1 } },
        { id: 'c', title: 'C', summary: 's', sketch: 'front', changes: { tip_width: 'x' } },
        { id: 'd', title: 'D', sketch: 'front', changes: { tip_width: -1 } },
        { id: 'e', title: 'E', summary: 's', sketch: 'yan', changes: { tip_width: -1 } },
      ],
    }
    expect(parseCases(raw).map((c) => c.id)).toEqual(['a'])
    expect(parseCases(null)).toEqual([])
  })
})
