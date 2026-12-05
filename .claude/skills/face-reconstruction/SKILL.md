---
name: face-reconstruction
description: Use for the Python backend that turns 3 phone photos (front, ±45°) into a person-specific, textured FLAME head — photo checks, MediaPipe landmarks, multi-view fit, nose silhouette refinement, metric scale, UV texture baking, GLB export, speed.
---

# Face reconstruction pipeline (photos → textured FLAME head)

Goal: the jury recognizes the person and THEIR nose (not FLAME's average), textured from their own photos, in under 1 minute on the RTX 5060 Ti. Similarity = 40 points; speed <1 min = +20. No training anywhere: pretrained models + per-person optimization.

## Environment (RTX 5060 Ti = Blackwell)
- NVIDIA driver recent enough for CUDA 12.8. Python 3.11 in a venv or conda env.
- `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` — then verify `torch.cuda.is_available()` and a matmul on GPU before anything else.
- `pip install fastapi uvicorn[standard] python-multipart mediapipe opencv-python numpy scipy trimesh pillow`
- nvdiffrast / PyTorch3D: try ONE for max 1 hour. If the build fails on cu128, use the NumPy fallback (below). Never block the team on it.
- MICA: optional. Old dependencies (insightface, specific torch) may not build on Blackwell. Only try it after v0.1 works.

## Assets (not committed)
- FLAME 2023 Open model (CC-BY-4.0) from the FLAME site (needs a free account).
- `FLAME_masks.pkl` (region masks incl. `nose`) and FLAME UV layout (`head_template` with UVs).
- MediaPipe→FLAME landmark embedding (barycentric coords on FLAME faces). Shipped in some FLAME-tracking repos (e.g. metrical-tracker / MICA family). Verify it in the first hours with a debug overlay.
- MediaPipe `face_landmarker.task` model file.

## Pipeline steps (each logs ms)
1. **Photo check** (`/check`): exactly one face; Laplacian variance ≥ threshold (blur); mean brightness range; yaw from landmarks ≈ 0 / +45 / −45 (±15° tolerance); glasses heuristic optional. Turkish messages: "Yüz bulunamadı", "Fotoğraf bulanık", "Başınızı biraz daha sağa çevirin", "Işık yetersiz".
2. **Landmarks**: MediaPipe on 0° and ±45° only. Do NOT trust MediaPipe at ±90° — use only the silhouette there.
3. **Init**: FLAME mean shape, expression 0 (neutral photos). MICA identity as init only if installed and fast.
4. **Multi-view fit** (PyTorch, Adam, ~200–400 steps total):
   - unknowns: shared shape β (first 100–300 comps), per-view rotation + translation, one shared focal length (phone photos, same phone).
   - loss = Σ_views ‖proj(FLAME_lmk) − MP_lmk‖² (weight nose/eye/mouth landmarks higher) + λ_β‖β‖² + small jaw/neck pose reg.
   - coarse-to-fine: rigid pose first (50 steps), then shape.
5. **Nose refinement** (the jury question "how is the nose personal?"):
   - free per-vertex offsets δ only on the `nose` mask vertices (+ falloff ring).
   - silhouette loss: segment the face/head (MediaPipe selfie/face segmentation or a simple skin mask); render FLAME silhouette in ±45/±90 views; penalize distance between rendered and photo profile edge in the nose region (chamfer on edge points is enough — no differentiable rasterizer needed).
   - plus nose landmark loss from 0°/±45°, Laplacian smoothness on δ, and a ‖δ‖ cap (~6 mm).
6. **Metric scale**: FLAME is in meters. Anchor scale with MICA (metric) or with mean interpupillary distance ≈ 63 mm from iris landmarks. Report the assumption on the slide.
7. **Texture baking** (UV 1024² or 2048²):
   - per view: for each texel → 3D point → project to photo → sample color.
   - visibility: z-buffer (nvdiffrast) or NumPy fallback: render per-vertex depth with a simple triangle rasterizer, or per-face normal·view test + occlusion approx.
   - weight = max(0, n·v)^k × visibility; normalize; per-view color match (mean/std in LAB on the overlap) before blending; feather seams; fill holes (back of head, under chin) with mean skin color + blur.
   - eyes: FLAME has separate eyeballs — texture from the front photo or a plain dark iris disc.
8. **Normalize pose**: upright, looking straight (+Z), origin between eyes. Same mesh frame for before and after.
9. **Export** (trimesh): GLB with embedded texture (unedited model) + OBJ/MTL/PNG option; `nose_regions.json` (per tool: vertex indices + weights); timing log.

## Debug first
Write `debug/<person>/<view>_overlay.png`: photo + detected landmarks (green) + projected FLAME landmarks (red) + projected mesh wireframe. Send these to Claude when something looks wrong (axis flips, UV v-flip, left/right mirroring are the classic bugs).

## Speed rules
- Load MediaPipe, FLAME and all tensors once at server start.
- Downscale photos to ~1024 px long side for landmarks.
- Cap iterations; early stop when loss stalls. Target: fit < 15 s, texture < 10 s, export < 3 s.
- `scripts/run_test_set.py <folder>` runs the whole pipeline headless for the test run.

## Video bonus (+5)
OpenCV: extract frames every ~0.3 s, MediaPipe yaw per frame, keep ~8 frames spread across −90..+90°. Add them as extra views in steps 4–7 (no extra model needed).

## Privacy
Volunteer photos and heads stay on the desktop, never pushed, deleted after the event.
