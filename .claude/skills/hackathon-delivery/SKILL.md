---
name: hackathon-delivery
description: Use when prioritizing work, checking the timeline, writing the README, preparing the test run, submission files or jury presentation for the Pro Sicht 3D nose hackathon (5–6 Dec 2026).
---

# Hackathon delivery and priorities

## Timeline (Istanbul time)
| When | Phase | Gate |
|---|---|---|
| Sat 15:00–16:00 | Kickoff: repo, CLAUDE.md, API contract, GPU env (cu128), test photos | GPU matmul works |
| 16:00–21:00 | Crude end-to-end | tag v0.1 = no more zero-score risk |
| 21:00–03:00 | Similarity: nose silhouette, multi-view texture, metric scale, editor complete | tag v0.2 |
| 03:00–09:00 | Speed (<1 min), stability, caliper test, responsive | tag v0.3 |
| 09:00–11:30 | Bonuses on stable code; 10:00 full rehearsal | — |
| 11:30–12:30 | Bug fixes only, final dry run | tag v1.0 at 12:30 |
| Sun 12:30–13:00 | Test run: 3 people, screen recorded with visible clock, ≤10 min each | upload by 13:00 |
| 13:30–16:00 | Presentations, 5 min per team | — |
Sleep shifts: A and C 03:00–07:00, B and D 07:00–10:00. Anything blocking >45 min → drop or simplify.

## Priority order
1. F1–F5: upload, checks, textured person-specific head, rotate/zoom. Without it: zero.
2. F6, F11: 6 basic tools with real mm/deg, undo/reset.
3. F7–F10: tool→camera, side-by-side, curtain, 6 views.
4. F12: GLB/OBJ + texture and change JSON.
5. Bonuses by value: speed <1 min (+20) > video (+5) = each extra person (+5) > extra tools > measurement lines > difference map > PDF sheet > responsive.

## Scoring
A similarity 40 · B tools 30 · C compare 20 · D presentation 10 · up to +35 bonus. Gray mesh or 2D output = 0 on A.

## Test run procedure (rehearse at 10:00)
1. Start screen recording with a visible clock (OBS or Windows Game Bar + clock widget on screen).
2. For each person: drop photos (+ video) → wait for model → open editor → export GLB + JSON. Or `scripts/run_test_set.py` then open in UI.
3. Person 1 first and alone. Persons 2 and 3 only if time remains.
4. Upload recording, GLBs, JSONs to hackathon.prosicht.com with the team code before 13:00.
GPU desktop is reached via AnyDesk (5-min sessions): keep backend and frontend servers running in their own terminals on the desktop; a reconnect must not restart anything. Keep a CPU fallback on one laptop.

## Rules
- Open pretrained models allowed; paid/closed 3D APIs forbidden; coding assistants allowed.
- Core flow written during the event.
- Declare every model license in the slides; mark non-commercial ones in the README: MICA (+ dataset), VGGT-1B weights, DECA, VHAP, FLAME texture data. Free: MediaPipe (Apache 2.0), FLAME 2023 Open (CC-BY-4.0), three.js, trimesh, FastAPI, OpenCV.
- Volunteer photos/models: written consent, never uploaded or committed, not in portfolio, deleted after the event.
- Hardware to declare: RTX 5060 Ti desktop, accessed remotely.

## README.md must contain
Setup (CUDA 12.8, cu128 PyTorch, npm), hardware, models + licenses (non-commercial marked), architecture (frontend → FastAPI → MediaPipe → FLAME multi-view fit → nose silhouette refinement → texture baking → GLB), how to run, limitations, "not a medical device".

## Slides (5–7) — answer the jury questions
1. Problem + live demo flow
2. Which model at which step and why; what we tried and dropped (Gaussian heads: no textured mesh; generic image-to-3D: invents detail; MICA if dropped: build issues)
3. What we added: multi-view fit, nose silhouette refinement, texture baking, real-mm tools
4. Proof: nose is personal (profile overlay), mm accuracy (unit tests + caliper MAE)
5. Timing per step + hardware
6. Limits and next steps (hair, lighting, more views)
7. Licenses + data privacy
Say "pretrained models + per-person optimization", not "we trained a model".
