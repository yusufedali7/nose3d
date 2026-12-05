"""FastAPI uç noktaları ve işlem hattı orkestrasyonu.

Sahibi: B

Sözleşme: contracts/api.md.
Akış: check → landmarks → fit (+ölçek) → nose → texture → export; her adım steps_ms'e yazılır.
Henüz hazır olmayan modüller (NotImplementedError) ya da eksik varlıklar sunucuyu düşürmez:
o adım atlanır, `warnings` listesine "STUB: ..." eklenir ve yedek (sahte) çıktı üretilir.

A modülleriyle örtük arayüz (yoksa ilgili adım atlanır, uyarı yazılır):
- fit.FitResult.eye_centers: (2, 3) göz merkezleri (metre) → metrik ölçek için mesh IPD.
- FlameModel.nose_mask: burun vertex indeksleri → nose_refine.refine_nose.
"""

from __future__ import annotations

import logging
import secrets
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import check as check_mod
from . import export as export_mod
from . import fit as fit_mod
from . import flame_model
from . import landmarks as landmarks_mod
from . import nose_refine, nose_regions, scale, texture

BACKEND_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BACKEND_DIR / "assets"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
FLAME_DIR = ASSETS_DIR / "flame"
LANDMARKER_PATH = ASSETS_DIR / "mediapipe" / "face_landmarker.task"

STEP_NAMES = ("check", "landmarks", "fit", "nose", "texture", "export")
VIEW_FIELDS = ("front", "right45", "left45", "right90", "left90")
LANDMARK_VIEWS = ("front", "right45", "left45")  # ±90°'de MediaPipe'a güvenilmez
TEXTURE_VIEWS = ("front",)  # doku v1: yalnızca ön; v2'de ±45 eklenecek
MAX_SIDE_PX = 1024
TEXTURE_SIZE = 1024

# Vite geliştirme/önizleme portları
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]

log = logging.getLogger("nose3d")


def _gpu_info() -> tuple[str | None, bool]:
    """torch kuruluysa GPU adını ve CUDA durumunu döndürür; değilse (None, False)."""
    try:
        import torch  # requirements-gpu.md ile ayrıca kurulur
    except ImportError:
        return None, False
    if not torch.cuda.is_available():
        return None, False
    return torch.cuda.get_device_name(0), True


def _attempt(label: str, warnings: list[str], fn, *args, **kwargs):
    """fn'i çağırır; hazır değilse/hata verirse None döner ve uyarı ekler (sunucu düşmez)."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        warnings.append(f"STUB: {label} henüz hazır değil")
    except Exception as e:  # noqa: BLE001 — tek adımın hatası tüm isteği düşürmemeli
        log.exception("%s başarısız", label)
        warnings.append(f"HATA: {label}: {e}")
    return None


def _load_models() -> tuple[dict, list[str]]:
    """Modelleri BİR KEZ yükler (plan §7.1). Eksikler None kalır, uyarıları döner."""
    warnings: list[str] = []
    models: dict = {"landmarker": None, "flame": None, "uv": None, "uv_raster": None}
    gpu, cuda = _gpu_info()
    device = "cuda" if cuda else "cpu"

    if LANDMARKER_PATH.exists():
        models["landmarker"] = _attempt("landmarks.load_landmarker", warnings, landmarks_mod.load_landmarker, LANDMARKER_PATH)
    else:
        warnings.append(f"STUB: MediaPipe modeli yok ({LANDMARKER_PATH.relative_to(BACKEND_DIR)})")

    if FLAME_DIR.is_dir() and any(FLAME_DIR.iterdir()):
        models["flame"] = _attempt("flame_model.load_flame", warnings, flame_model.load_flame, FLAME_DIR, device)
        uv = _attempt("flame_model.load_uv_template", warnings, flame_model.load_uv_template, FLAME_DIR)
        if uv is not None:
            models["uv"] = uv
            t0 = time.perf_counter()
            models["uv_raster"] = texture.rasterize_uv(uv[0], uv[1], TEXTURE_SIZE)
            log.info("UV raster %d² hazır (%d ms)", TEXTURE_SIZE, (time.perf_counter() - t0) * 1000)
    else:
        warnings.append(f"STUB: FLAME varlıkları yok ({FLAME_DIR.relative_to(BACKEND_DIR)})")

    log.info("Modeller yüklendi: %s | device=%s gpu=%s", {k: v is not None for k, v in models.items()}, device, gpu)
    return models, warnings


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not log.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    app.state.models, app.state.startup_warnings = _load_models()
    for w in app.state.startup_warnings:
        log.warning(w)
    yield
    app.state.models.clear()


app = FastAPI(title="nose3d", version="0.1", lifespan=lifespan)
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
            log.info("adım %-9s %6d ms", name, self.steps_ms[name])

    @property
    def elapsed_ms(self) -> int:
        return round((time.perf_counter() - self.start) * 1000)


def _new_model_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


async def _read_images(uploads: dict[str, UploadFile | None]) -> tuple[dict[str, np.ndarray], list[str]]:
    """Yüklenen fotoğrafları RGB uint8'e çözer, uzun kenarı MAX_SIDE_PX'e küçültür."""
    images: dict[str, np.ndarray] = {}
    unreadable: list[str] = []
    for view, up in uploads.items():
        if up is None:
            continue
        data = np.frombuffer(await up.read(), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if bgr is None:
            unreadable.append(view)
            continue
        h, w = bgr.shape[:2]
        s = MAX_SIDE_PX / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        images[view] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return images, unreadable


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
    uploads = {"front": front, "right45": right45, "left45": left45, "right90": right90, "left90": left90}
    images, unreadable = await _read_images(uploads)
    issues = [
        {"view": v, "code": "NO_FACE", "message_tr": "Fotoğraf okunamadı. Lütfen JPG veya PNG yükleyin."}
        for v in unreadable
    ]
    warnings: list[str] = []
    found = _attempt("check.check_images", warnings, check_mod.check_images, images) if images else None
    issues += found or []
    for w in warnings:
        log.warning("/check: %s", w)
    return {"ok": not issues, "issues": issues}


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
    models = app.state.models
    warnings: list[str] = list(app.state.startup_warnings)
    model_id = _new_model_id()
    out_dir = OUTPUTS_DIR / model_id
    (out_dir / "debug").mkdir(parents=True, exist_ok=True)

    uploads = {"front": front, "right45": right45, "left45": left45, "right90": right90, "left90": left90}
    images, unreadable = await _read_images(uploads)
    warnings += [f"{v}: fotoğraf okunamadı" for v in unreadable]
    if video is not None:
        warnings.append("STUB: video henüz kullanılmıyor")

    with timer.step("check"):
        if images:
            issues = _attempt("check.check_images", warnings, check_mod.check_images, images) or []
            warnings += [f"{i['view']}: {i['message_tr']}" for i in issues]

    with timer.step("landmarks"):
        lms: dict[str, np.ndarray] = {}
        if models["landmarker"] is not None:
            for view in LANDMARK_VIEWS:
                if view in images:
                    lm = _attempt(f"landmarks.detect_landmarks[{view}]", warnings, landmarks_mod.detect_landmarks, models["landmarker"], images[view])
                    if lm is not None:
                        lms[view] = lm
        else:
            warnings.append("STUB: landmark adımı atlandı")

    with timer.step("fit"):
        fit = None
        if models["flame"] is not None and lms:
            sizes = {v: images[v].shape[:2] for v in lms}
            fit = _attempt("fit.fit_multiview", warnings, fit_mod.fit_multiview, models["flame"], lms, sizes)
        else:
            warnings.append("STUB: fit adımı atlandı")
        vertices = None if fit is None else np.asarray(fit.vertices, dtype=np.float64)
        if vertices is not None:
            eyes = getattr(fit, "eye_centers", None)
            if eyes is not None and "front" in lms:
                est = _attempt("scale.estimate_scale", warnings, scale.estimate_scale, lms["front"], float(np.linalg.norm(np.subtract(*eyes))))
                if est is not None:
                    vertices = scale.apply_scale(vertices, est.scale)
                    # Ölçek orijin (göz ortası) etrafında: aynı görüntü için kamera ötelemesi de ölçeklenmeli,
                    # yoksa doku izdüşümü kayar. fit de güncellenir ki nose_refine ölçekli mesh'i görsün.
                    fit.vertices = vertices
                    fit.eye_centers = np.asarray(eyes) * est.scale
                    for cam in fit.cameras.values():
                        cam.t = np.asarray(cam.t, dtype=np.float64) * est.scale
                    log.info("ölçek=%.4f kaynak=%s IPD=%.1f mm", est.scale, est.source, est.target_ipd_m * 1000)
            else:
                warnings.append("STUB: metrik ölçek atlandı (eye_centers yok)")

    with timer.step("nose"):
        if vertices is not None:
            refined = _attempt("nose_refine.refine_nose", warnings, nose_refine.refine_nose, models["flame"], fit, images, getattr(models["flame"], "nose_mask", None))
            if refined is not None:
                vertices = np.asarray(refined, dtype=np.float64)
        else:
            warnings.append("STUB: burun iyileştirme atlandı")

    with timer.step("texture"):
        tex = None
        if vertices is not None and models["uv"] is not None:
            views = {v: images[v] for v in TEXTURE_VIEWS if v in images}
            tex = _attempt(
                "texture.bake_texture", warnings, texture.bake_texture,
                vertices, models["flame"].faces, models["uv"][0], models["uv"][1], views, fit.cameras,
                raster=models["uv_raster"],
            )
        else:
            warnings.append("STUB: doku adımı atlandı")

    with timer.step("export"):
        real = vertices is not None and models["uv"] is not None
        if real:
            if tex is None:
                tex = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 3), texture.DEFAULT_SKIN_RGB, dtype=np.uint8)
            faces = np.asarray(models["flame"].faces)
            uv, uv_faces = models["uv"]
            real = _attempt("export.export_glb", warnings, export_mod.export_glb, vertices, faces, uv, uv_faces, tex, out_dir / "head.glb") is not None
            if real:
                _attempt("export.export_obj", warnings, export_mod.export_obj, vertices, faces, uv, uv_faces, tex, out_dir / "obj")
        if not real:
            _write_stub_glb(out_dir / "head.glb")
        regions = None
        if vertices is not None:
            regions = _attempt("nose_regions.build_nose_regions", warnings, nose_regions.build_nose_regions, vertices, np.asarray(models["flame"].faces))
        if regions is None or _attempt("export.write_nose_regions", warnings, export_mod.write_nose_regions, regions, out_dir / "nose_regions.json") is None:
            export_mod.write_nose_regions(_stub_regions(), out_dir / "nose_regions.json")

    resp = {
        "model_id": model_id,
        "glb_url": f"/outputs/{model_id}/head.glb",
        "nose_regions_url": f"/outputs/{model_id}/nose_regions.json",
        "elapsed_ms": timer.elapsed_ms,
        "steps_ms": timer.steps_ms,
        "warnings": warnings,
    }
    log.info("reconstruct %s elapsed_ms=%d steps_ms=%s", model_id, resp["elapsed_ms"], timer.steps_ms)
    return resp


def _write_stub_glb(path: Path) -> None:
    """SAHTE çıktı: 10 cm'lik küp GLB (FLAME/fit hazır olmadığında)."""
    export_mod.trimesh.creation.box(extents=(0.1, 0.1, 0.1)).export(path)


def _stub_regions() -> dict:
    """Şemaya uyan boş nose_regions (plan §3.3 örneği, araç yok)."""
    return {
        "version": 1,
        "units": "meters",
        "vertex_count": 5023,
        "landmarks": {"pronasale": 0, "subnasale": 0, "nasion": 0, "alare_l": 0, "alare_r": 0},
        "tools": [],
    }
