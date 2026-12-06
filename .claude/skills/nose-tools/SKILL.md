---
name: nose-tools
description: Use when implementing or debugging the nose editing sliders — FLAME nose regions, smooth falloff deformation in three.js, real mm/degree accuracy, symmetry, undo/reset, change JSON, measurement lines and caliper validation.
---

# Nose editing tools

Each tool = one slider that deforms one predefined nose region by real mm or degrees, with smooth falloff (no steps, tears or holes), symmetric where required, still anatomical at range ends. Worth 30 points (24 for the 6 basic tools).

## Tools
| id | Turkish label | Reference view | Unit, range (widened; tools/nose_range_sweep.py) | Level |
|---|---|---|---|---|
| dorsal_hump | Burun sırtı kemeri | profile | mm, −5 / +4 | basic |
| tip_projection | Burun ucu çıkıklığı | profile, bottom | mm, ±5 | basic |
| tip_rotation | Burun ucu kalkıklığı | profile | deg, ±25 | basic |
| tip_width | Burun ucu genişliği | front, bottom | mm, −3.5 / +2 | basic |
| alar_base_width | Kanat tabanı genişliği | front, bottom | mm, −5 / +4 | basic |
| dorsal_width | Burun sırtı genişliği | front | mm, ±1.5 | basic |
| radix | Burun kökü | profile | mm, −4 / +3.5 | extra |
| nose_length | Burun uzunluğu | profile | mm, ±6 | extra |
| columella | Delikler arası köprü | profile, bottom | mm, −4 / +3.5 | extra |
| alar_flare | Kanat açıklığı | bottom, front | mm, ±4 | extra |
| deviation | Eğrilik düzeltme | front | %, 0–100 | extra |
| supratip | Uç üstü çukurluğu | profile, 45° | mm, −4 / +2.5 | extra |

## Where regions come from
- FLAME topology is fixed → define each region ONCE as vertex indices + a center + radius. Export as `nose_regions.json` from the backend (or a static file in the frontend).
- Build them visually: VHAP's `flame_editor.py` or a quick three.js page that highlights clicked vertex indices. Start from `FLAME_masks.pkl['nose']`.
- Landmark-like anchor vertices to pick once: nasion (radix), rhinion (hump peak), pronasale (tip), subnasale, left/right alar base, left/right alar crease.

## Deformation
- weights: `w = (1 − (d/r)²)²` for d < r, else 0 (smooth to zero at the edge). d measured on the mesh surface or in 3D from the region center.
- displacement = `value_mm * 0.001 * dir * w` (mesh in meters):
  - hump, projection, radix, supratip: dir = +Z (anterior) of the normalized head
  - widths, flare: dir = ±X by side → symmetric by construction (mirror about X = 0)
  - length: dir = along nasion→tip axis
  - tip rotation: rotate tip-region vertices about a pivot at subnasale around the X axis by value_deg × w
  - deviation: move midline vertices towards X = 0 by percent × current offset
- final = base + Σ tool displacements (order-independent → reset/undo trivial).
- three.js: keep `basePositions` Float32Array; on slider input recompute into `geometry.attributes.position`, set `needsUpdate = true`, `computeVertexNormals()`. UVs untouched so the texture follows.
- If the FLAME nose looks faceted when deformed, subdivide the nose area once (loop subdivision) on the backend before export — keep vertex mapping.

## Accuracy and validation (jury: "how do you know 2 mm is 2 mm?")
- Unit test: apply +2 mm → peak vertex moves 2.000 mm (within 0.05). Run for every tool at both range ends.
- Symmetry test: mirrored left/right vertices move equally (except deviation).
- Range test: at the limits, no self-intersection, no spike (max edge-length change < 30%).
- Caliper test (from Yusuf's plan): measure real alar width and nose length of each teammate with a caliper; compare with the reconstructed model (after metric scale). Report mean absolute error in mm on a slide.

## State and export
- `edits = { tool_id: value }`, history stack for undo, reset = clear both.
- JSON: `{ "person": "...", "created": "...", "units": {"length":"mm","angle":"deg"}, "edits": [{ "tool": "dorsal_hump", "label": "Burun sırtı kemeri", "value": -2.0, "unit": "mm" }] }`.

## Measurement lines (bonus F15)
Nasofrontal angle, nasolabial angle, tip projection (Goode ratio), nose length — computed from the anchor vertices, drawn as lines + labels in the profile view, updating live. Ready-made ratio formulas: `face-aesthetics-analysis` repo.
