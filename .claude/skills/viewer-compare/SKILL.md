---
name: viewer-compare
description: Use for the React + three.js frontend — upload screen with photo checks, 3D viewer, tool panel, 6 standard cameras, tool→camera switch, before/after side-by-side and curtain compare, difference map, GLB/JSON/PDF export, responsive layout.
---

# Frontend: viewer and before/after comparison

## Stack and install
- Node 20+, `npm create vite@latest frontend -- --template react-ts`
- `npm i three @react-three/fiber @react-three/drei jspdf`
- `npm i -D @types/three`
- Dev against a plain FLAME GLB from the start; never wait for the backend.

## Screens (Turkish UI, big controls — doctor and patient look together)
1. **Upload (Yükleme)**: 3 labeled drop zones (Ön, Sağ çapraz, Sol çapraz) each with a small pose sketch; optional zones (Sağ profil, Sol profil, Video). `<input type="file" accept="image/*" capture="user">` for phones. Call `/check` on drop and show per-photo warnings. Generate button disabled until 3 valid photos. Progress bar + live elapsed timer (F18).
2. **Editor (Düzenleme)**: model fills the screen; side panel (bottom sheet on mobile) with one slider per tool showing live value ("+2.0 mm", "−5°"); buttons: 6 views, Geri al, Sıfırla.
3. **Compare (Karşılaştırma)**: side by side with the SAME camera + curtain view; difference-map toggle; export buttons.
Empty/error states in words: "Henüz fotoğraf yüklenmedi", "Model oluşturulamadı, fotoğrafları kontrol edin". Footer: "Bu araç tıbbi karar yerine geçmez."

## Cameras
- 6 presets `{position, target, up}` around the normalized head (origin between eyes, +Z toward camera): Ön 0°, Sağ çapraz +45°, Sağ profil +90°, Sol çapraz −45°, Sol profil −90°, Alt (from below, looking up at the nose).
- Animate (~400 ms lerp) to a preset on button click AND when a tool's slider is focused (tool → its reference view from the nose-tools skill).
- Use a PerspectiveCamera with small FOV (~25°) so views look like clinical photos.

## Before / after
- Two meshes, one texture: `baseMesh` (original positions) and `editedMesh`.
- Side by side: one renderer, `setViewport` + `setScissor` + `setScissorTest(true)`, same camera, render twice.
- Curtain: same canvas, scissor split at the draggable x; left = Öncesi, right = Sonrası; label both always.
- Difference map (F16): per-vertex |edited − base| in mm → vertex colors (0 mm neutral → 4 mm red) + small legend.
- Lighting: soft hemisphere + one key light; tone mapping off or ACES consistently for both.

## Export
- Unedited textured GLB (required) — download the backend file, or `GLTFExporter` `{ binary: true }` on baseMesh.
- Change JSON (from nose-tools skill).
- PDF/PNG sheet (F17): render each of the 6 views before/after to an offscreen canvas → 2×6 grid → jsPDF.

## Performance
- Update BufferGeometry in place on slider input; no React re-render of the scene per tick.
- `frameloop="demand"` and `invalidate()` after changes.

## Responsive (F19)
CSS grid: desktop = viewer + right panel; under 768 px = viewer on top, tools as a bottom sheet with large sliders. OrbitControls already handles touch rotate/pinch.
