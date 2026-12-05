"""FastAPI uç noktaları.

Sahibi: B

Sözleşme: contracts/api.md. v0.0: /check ve /reconstruct SAHTE (stub) veri döndürür;
gerçek işlem hattı (landmarks → fit → nose → texture → export) rol sahiplerince bağlanır.
"""

from __future__ import annotations

import json
import secrets
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

BACKEND_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BACKEND_DIR / "assets"
OUTPUTS_DIR = BACKEND_DIR / "outputs"

STEP_NAMES = ("check", "landmarks", "fit", "nose", "texture", "export")

# Vite geliştirme/önizleme portları
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _gpu_info() -> tuple[str | None, bool]:
    """torch kuruluysa GPU adını ve CUDA durumunu döndürür; değilse (None, False)."""
    try:
        import torch  # requirements-gpu.md ile ayrıca kurulur
    except ImportError:
        return None, False
    if not torch.cuda.is_available():
        return None, False
    return torch.cuda.get_device_name(0), True


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Modeller (MediaPipe, FLAME) burada BİR KEZ yüklenecek (plan §7.1) → app.state.
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    app.state.models = {}
    yield
    app.state.models.clear()


app = FastAPI(title="nose3d", version="0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


class StepTimer:
    """Adım başına süre ölçümü (time.perf_counter) → steps_ms."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.steps_ms: dict[str, int] = {}

    @contextmanager
    def step(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.steps_ms[name] = round((time.perf_counter() - t0) * 1000)

    @property
    def elapsed_ms(self) -> int:
        return round((time.perf_counter() - self.start) * 1000)


def _new_model_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


@app.get("/health")
def health() -> dict:
    gpu, cuda = _gpu_info()
    return {"ok": True, "gpu": gpu, "cuda": cuda}


@app.post("/check")
async def check(
    front: UploadFile = File(...),
    right45: UploadFile = File(...),
    left45: UploadFile = File(...),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
) -> dict:
    # STUB: gerçek kontroller app/check.py (D + B)
    return {"ok": True, "issues": []}


@app.post("/reconstruct")
async def reconstruct(
    front: UploadFile = File(...),
    right45: UploadFile = File(...),
    left45: UploadFile = File(...),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
) -> dict:
    timer = StepTimer()
    model_id = _new_model_id()
    out_dir = OUTPUTS_DIR / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # STUB: her adım boş; gerçek modüller bağlanınca ilgili blokların içi dolar.
    with timer.step("check"):
        pass
    with timer.step("landmarks"):
        pass
    with timer.step("fit"):
        pass
    with timer.step("nose"):
        pass
    with timer.step("texture"):
        pass
    with timer.step("export"):
        _write_stub_outputs(out_dir)

    return {
        "model_id": model_id,
        "glb_url": f"/outputs/{model_id}/head.glb",
        "nose_regions_url": f"/outputs/{model_id}/nose_regions.json",
        "elapsed_ms": timer.elapsed_ms,
        "steps_ms": timer.steps_ms,
        "warnings": ["STUB: sahte çıktı (v0.0)"],
    }


def _write_stub_outputs(out_dir: Path) -> None:
    """SAHTE çıktı: 10 cm'lik küp GLB + plan §3.3 örneğine uyan nose_regions.json."""
    import trimesh

    trimesh.creation.box(extents=(0.1, 0.1, 0.1)).export(out_dir / "head.glb")
    stub_regions = {
        "version": 1,
        "units": "meters",
        "vertex_count": 5023,
        "landmarks": {"pronasale": 0, "subnasale": 0, "nasion": 0, "alare_l": 0, "alare_r": 0},
        "tools": [],
    }
    (out_dir / "nose_regions.json").write_text(json.dumps(stub_regions, ensure_ascii=False, indent=2), encoding="utf-8")
