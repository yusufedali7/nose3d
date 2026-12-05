# backend/

Sahibi: **B** (`main.py`, `scale.py`, `texture.py`, `export.py`), **A** (`landmarks.py`, `flame_model.py`, `fit.py`, `nose_refine.py`), **C + A** (`nose_regions.py`), **D** (`check.py`, `video.py`). Backend PR'larını **A** birleştirir.

Python 3.11, FastAPI, PyTorch cu128 (bkz. `requirements-gpu.md`).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
# GPU: requirements-gpu.md
uvicorn app.main:app --reload --port 8000
pytest tests
```

- `assets/` — FLAME + MediaPipe modeli (**git'e girmez**, bkz. `scripts/download_assets.md`)
- `outputs/` — üretilen modeller (**git'e girmez**)
