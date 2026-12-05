"""FastAPI uç noktaları ve işlem hattı orkestrasyonu.

Sahibi: B

Sözleşme: contracts/api.md.
Akış: check → landmarks → fit (+ölçek tahmini) → nose → texture → export (+ölçek uygulanır);
her adım steps_ms'e yazılır. Henüz hazır olmayan modüller (NotImplementedError / fonksiyon yok)
ya da eksik varlıklar sunucuyu düşürmez: o adım atlanır, `warnings` listesine "STUB: ..." eklenir
ve yedek (sahte) çıktı üretilir.

A modülleri (a-fitting) ile arayüz:
- flame_model.load_flame(ASSETS_DIR, device) → FlameModel (.faces, .masks, .mp_landmark_indices);
  varlıklar backend/assets/ altında dosya ADIYLA aranır.
- landmarks.Landmarks(ASSETS_DIR, flame.mp_landmark_indices).detect(rgb) → Detection | None
- fit.fit_detections(flame, dets, debug_dir, images) → FitResult (vertices: kafa çerçevesi, orijin
  gözlerin ortası, ölçek 1; cameras: fit.Camera, OpenCV kuralı)
- nose_refine.refine_nose(flame, fit, images, flame.masks["nose"], dets=dets) → (5023, 3)

Ölçek: perspektifte (s·X, s·t) aynı görüntüyü verir; fit kameraları ölçeksiz vertex'lerle tutarlıdır.
Bu yüzden nose ve texture fit çerçevesinde çalışır, metrik ölçek yalnızca export'ta uygulanır.
"""

from __future__ import annotations

import inspect
import logging
import os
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
from . import nose_refine, nose_regions, scale, texture, video_frames

BACKEND_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BACKEND_DIR / "assets"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
STEP_NAMES = ("check", "landmarks", "video", "fit", "nose", "texture", "export")
VIEW_FIELDS = ("front", "right45", "left45", "right90", "left90")
TEXTURE_VIEWS = ("front", "right45", "left45")  # doku v2: ±90 siluet içindir, dokuya girmez
DEBUG_OVERLAYS = os.environ.get("NOSE3D_DEBUG", "1") != "0"  # fit overlay PNG'leri (hız turunda 0)
MAX_SIDE_PX = 1024
# Video kareleri dokuda: fotoğraf = 1; 0 → dokuya girmez (varsayılan: p05'te düşük çözünürlüklü (352×624) kareler
# ±45/yan görünümde dikiş ve bulanıklık getirdi). Dokudaki kareler fit kameralarını kullanır: yalnızca
# fit.VIDEO_VIEW_WEIGHT > 0 iken etkilidir.
VIDEO_TEXTURE_WEIGHT = float(os.environ.get("NOSE3D_VIDEO_TEXTURE_WEIGHT", "0"))
VIDEO_UNUSABLE_TR = "Video kullanılamadı, sadece fotoğraflar kullanıldı"
TEXTURE_SIZE = 1024
# Doku v3 (görünmeyen bölgeler: silüet payı, güven karışımı, kıyafet reddi, saç/cilt mesh dolgusu).
# 0 → v2 davranışı (önce/sonra karşılaştırması için).
TEXTURE_V3 = os.environ.get("NOSE3D_TEXTURE_V3", "1") != "0"
TEXTURE_V2_KW = dict(fill="blur", min_confidence=0, silhouette_margin=0)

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


def _rgb_str(rgb) -> str | None:
    return None if rgb is None else "(%d,%d,%d)" % tuple(np.rint(rgb).astype(int))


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


def _a_func(module, name: str, warnings: list[str]):
    """A modülündeki fonksiyonu/sınıfı döndürür; dalda henüz yoksa STUB uyarısı ekleyip None döner."""
    fn = getattr(module, name, None)
    if fn is None:
        warnings.append(f"STUB: {module.__name__.rsplit('.', 1)[-1]}.{name} henüz hazır değil")
    return fn


def _load_uv(warnings: list[str]):
    """UV düzeni (vt, ft). Önce A'nın load_uv_template'i (flame_uv.npz); o yoksa FLAME_texture.npz'den
    YALNIZCA vt/ft okunur (istatistiksel doku kullanılmaz)."""
    probe: list[str] = []
    uv = _attempt("flame_model.load_uv_template", probe, flame_model.load_uv_template, ASSETS_DIR)
    if uv is not None:
        return uv
    hits = sorted(ASSETS_DIR.rglob("FLAME_texture.npz"))
    if not hits:
        warnings.extend(probe)
        return None
    with np.load(hits[0]) as z:
        uv = (z["vt"].astype(np.float64), z["ft"].astype(np.int64))
    warnings.append("UV: flame_uv.npz yok, FLAME_texture.npz'den yalnızca vt/ft okundu")
    return uv


def _load_models() -> tuple[dict, list[str]]:
    """Modelleri BİR KEZ yükler (plan §7.1). Eksikler None kalır, uyarıları döner."""
    warnings: list[str] = []
    models: dict = {"landmarks": None, "flame": None, "uv": None, "uv_raster": None}
    gpu, cuda = _gpu_info()
    device = "cuda" if cuda else "cpu"

    models["flame"] = _attempt("flame_model.load_flame", warnings, flame_model.load_flame, ASSETS_DIR, device)
    Landmarks = _a_func(landmarks_mod, "Landmarks", warnings)
    if Landmarks is not None and models["flame"] is not None:
        models["landmarks"] = _attempt(
            "landmarks.Landmarks", warnings, Landmarks, ASSETS_DIR, getattr(models["flame"], "mp_landmark_indices", None)
        )

    uv = _load_uv(warnings)
    if uv is not None:
        models["uv"] = uv
        t0 = time.perf_counter()
        models["uv_raster"] = texture.rasterize_uv(uv[0], uv[1], TEXTURE_SIZE)
        log.info("UV raster %d² hazır (%d ms)", TEXTURE_SIZE, (time.perf_counter() - t0) * 1000)

    log.info("Modeller yüklendi: %s | device=%s gpu=%s", {k: v is not None for k, v in models.items()}, device, gpu)
    return models, warnings


def _mesh_ipd(flame, vertices: np.ndarray) -> float | None:
    """Mesh'teki göz küresi merkezleri arası mesafe (FLAME_masks: left_eyeball / right_eyeball)."""
    masks = getattr(flame, "masks", None) or {}
    if "left_eyeball" not in masks or "right_eyeball" not in masks:
        return None
    left = vertices[np.asarray(masks["left_eyeball"])].mean(0)
    right = vertices[np.asarray(masks["right_eyeball"])].mean(0)
    return float(np.linalg.norm(left - right))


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
        rgb = decode_image(await up.read())
        if rgb is None:
            unreadable.append(view)
            continue
        h, w = rgb.shape[:2]
        s = MAX_SIDE_PX / max(h, w)
        if s < 1:
            rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        images[view] = rgb
    return images, unreadable


def decode_image(data: bytes) -> np.ndarray | None:
    """Fotoğraf baytlarını HxWx3 RGB uint8'e çözer; okunamazsa None.

    Önce OpenCV (JPG/PNG/WebP; EXIF yönünü uygular). Okuyamazsa Pillow: iPhone'un varsayılan HEIC/HEIF
    biçimi `pillow-heif` ile açılır, EXIF yönü uygulanır. pillow-heif kurulu değilse yalnızca HEIC okunamaz.
    """
    if not data:
        return None
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    import io

    from PIL import Image, ImageOps

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    try:
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except Exception:  # noqa: BLE001 — bozuk/desteklenmeyen dosya → "fotoğraf okunamadı"
        return None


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
    video_bytes = await video.read() if video is not None else b""

    with timer.step("check"):
        if images:
            issues = _attempt("check.check_images", warnings, check_mod.check_images, images) or []
            warnings += [f"{i['view']}: {i['message_tr']}" for i in issues]

    flame = models["flame"]

    with timer.step("landmarks"):
        dets: dict = {}
        if models["landmarks"] is not None:
            for view, img in images.items():  # fit hangi görünümleri kullanacağına kendisi karar verir
                det = _attempt(f"landmarks.detect[{view}]", warnings, models["landmarks"].detect, img)
                if det is not None:
                    dets[view] = det
                else:
                    warnings.append(f"{view}: yüz bulunamadı")
        else:
            warnings.append("STUB: landmark adımı atlandı")

    with timer.step("video"):
        video_images: dict[str, np.ndarray] = {}
        if video_bytes:  # yüklenen video her zaman işlenir (kullanılamazsa uyarı); fit ağırlığı 0 ise fit onu atlar
            vv = _attempt("video_frames.extract_views", warnings, _video_views, video_bytes, out_dir, models, dets)
            if vv is not None and vv.usable:
                dets.update(vv.dets)
                video_images = vv.images
                log.info("video görünümleri: %s", vv.report.get("views"))
            else:
                log.warning("video kullanılamadı: %s", None if vv is None else vv.report.get("reason"))
                warnings.append(VIDEO_UNUSABLE_TR)

    with timer.step("fit"):
        fit = None
        fit_detections = _a_func(fit_mod, "fit_detections", warnings) if flame is not None else None
        if fit_detections is not None and "front" in dets:
            fit = _attempt(
                "fit.fit_detections", warnings, fit_detections, flame, dets,
                debug_dir=out_dir / "debug" if DEBUG_OVERLAYS else None, images={**images, **video_images},
            )
        else:
            warnings.append("STUB: fit adımı atlandı" + ("" if "front" in dets or not dets else " (ön fotoğrafta yüz yok)"))
        vertices = None if fit is None else np.asarray(fit.vertices, dtype=np.float64)  # fit çerçevesi, ölçek 1
        metric_scale = None
        if vertices is not None:
            log.info("fit iç adımları: %s | px hata: %s", getattr(fit, "steps_ms", {}), getattr(fit, "px_error", {}))
            ipd = _mesh_ipd(flame, vertices)
            if ipd and "front" in dets:
                est = _attempt("scale.estimate_scale", warnings, scale.estimate_scale, dets["front"].points478, ipd)
                if est is not None:
                    metric_scale = est.scale
                    log.info("ölçek=%.4f kaynak=%s IPD=%.1f mm", est.scale, est.source, est.target_ipd_m * 1000)
            else:
                warnings.append("metrik ölçek atlandı (göz küresi maskesi yok)")

    with timer.step("nose"):
        if vertices is not None:
            nose_mask = (getattr(flame, "masks", None) or {}).get("nose")
            extra = {"dets": dets} if "dets" in inspect.signature(nose_refine.refine_nose).parameters else {}
            refined = _attempt(
                "nose_refine.refine_nose", warnings, nose_refine.refine_nose, flame, fit, images, nose_mask, **extra
            )
            if refined is not None:
                vertices = np.asarray(refined, dtype=np.float64)
        else:
            warnings.append("STUB: burun iyileştirme atlandı")

    with timer.step("texture"):
        tex = None
        if vertices is not None and models["uv"] is not None:
            views = {v: images[v] for v in TEXTURE_VIEWS if v in images and v in fit.cameras}
            if VIDEO_TEXTURE_WEIGHT > 0:
                views |= {v: im for v, im in video_images.items() if v in fit.cameras}
            masks = getattr(flame, "masks", None) or {}
            eyes = [masks[k] for k in ("left_eyeball", "right_eyeball") if k in masks]
            tex_ms: dict = {}
            tex_dbg: dict = {}
            v3_kw = dict(regions=masks, debug=tex_dbg) if TEXTURE_V3 else TEXTURE_V2_KW
            # fit çerçevesindeki (ölçeksiz) vertex'ler + fit kameraları: izdüşüm tutarlı kalır
            tex = _attempt(
                "texture.bake_texture", warnings, texture.bake_texture,
                vertices, flame.faces, models["uv"][0], models["uv"][1], views, fit.cameras,
                raster=models["uv_raster"], eyes=eyes or None, nose=masks.get("nose"), timings=tex_ms,
                view_weights={v: VIDEO_TEXTURE_WEIGHT for v in video_images}, **v3_kw,
            )
            log.info("doku iç adımları: %s | görünümler: %s | v3=%s cilt=%s saç=%s reddedilen=%s", tex_ms,
                     sorted(views), TEXTURE_V3, _rgb_str(tex_dbg.get("skin_rgb")), _rgb_str(tex_dbg.get("hair_rgb")),
                     tex_dbg.get("rejected"))
            if DEBUG_OVERLAYS and "confidence" in tex_dbg:  # beyaz = fotoğraftan, siyah = doldurulan
                (out_dir / "debug").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_dir / "debug" / "texture_confidence.png"),
                            np.rint(tex_dbg["confidence"] * 255).astype(np.uint8))
            if DEBUG_OVERLAYS:  # son mesh'in fotoğrafa izdüşümü: eksen/ayna hatası kanıtı
                for v in fit.cameras:
                    if v in images:
                        _attempt(f"debug[{v}]", warnings, texture.save_projection_overlay, images[v], vertices,
                                 flame.faces, fit.cameras[v], out_dir / "debug" / f"{v}_mesh.png")
        else:
            warnings.append("STUB: doku adımı atlandı")

    with timer.step("export"):
        if vertices is not None and metric_scale is not None:
            vertices = scale.apply_scale(vertices, metric_scale)  # orijin = gözlerin ortası
        real = vertices is not None and models["uv"] is not None
        if real:
            if tex is None:
                tex = np.full((TEXTURE_SIZE, TEXTURE_SIZE, 3), texture.DEFAULT_SKIN_RGB, dtype=np.uint8)
            faces = np.asarray(flame.faces)
            uv, uv_faces = models["uv"]
            real = _attempt("export.export_glb", warnings, export_mod.export_glb, vertices, faces, uv, uv_faces, tex, out_dir / "head.glb") is not None
            if real:
                _attempt("export.export_obj", warnings, export_mod.export_obj, vertices, faces, uv, uv_faces, tex, out_dir / "obj")
        if not real:
            _write_stub_glb(out_dir / "head.glb")
        regions = None
        if vertices is not None:
            regions = _attempt("nose_regions.build_nose_regions", warnings, nose_regions.build_nose_regions, vertices, np.asarray(flame.faces))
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


def _video_views(data: bytes, out_dir: Path, models: dict, dets: dict):
    """Video baytları → video_frames.VideoViews (geçici dosya; video saklanmaz)."""
    if models["landmarks"] is None:
        return None
    path = out_dir / "upload_video.tmp"
    path.write_bytes(data)
    try:
        photo_yaws = [float(d.yaw) for d in dets.values()]
        return video_frames.extract_views(path, models["landmarks"], photo_yaws=photo_yaws)
    finally:
        path.unlink(missing_ok=True)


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
