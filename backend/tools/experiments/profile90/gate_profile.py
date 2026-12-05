"""Gate: LOO fit (H hariç) → diğer yan görünüm S'nin silueti ile burun δ → H'de ayrılmış hata."""
import importlib.util, logging, sys
from pathlib import Path
import numpy as np
B = Path("C:/nose3d/backend"); sys.path.insert(0, str(B)); sys.path.insert(0, str(B / "tools"))
spec = importlib.util.spec_from_file_location("nr_profile", Path(__file__).with_name("nr_profile.py"))
nrp = importlib.util.module_from_spec(spec); sys.modules["nr_profile"] = nrp; spec.loader.exec_module(nrp)
from app.fit import _models, fit_detections, landmark_weights
from app.landmarks import load_image
from debug_overlay import find_views
from eval_heldout import evaluate
logging.basicConfig(level=logging.INFO, format="%(message)s")
person = Path(sys.argv[1]); out = Path("C:/nose3d/debug") / person.name / "gate"
fl, lm = _models(B / "assets"); seg = nrp.Segmenter(B / "assets"); nose_l = landmark_weights(fl) >= 3.0
images = {v: load_image(p) for v, p in find_views(person).items()}
dets = {v: d for v, im in images.items() if (d := lm.detect(im)) is not None}
print("GATE start")
for H, S in (("right90", "left90"), ("left90", "right90")):
    views = [v for v in dets if v != H]
    fit = fit_detections(fl, dets, views=views)
    rep = {}
    V = nrp.refine_nose(fl, fit, {S: images[S]}, fl.masks["nose"], dets={v: dets[v] for v in views}, segmenter=seg,
                        report=rep, debug_dir=out)
    for pm in ("all", "nonose"):
        b = evaluate(fl, fit, dets[H], H, images[H], out / f"base_{pm}_{H}.png", pm, nose_l)
        a = evaluate(fl, fit, dets[H], H, images[H], out / f"refined_{pm}_{H}.png", pm, nose_l, vertices=V)
        print(f"GATE held-out {H} (refine from {S}) pose={pm}: all {b['all_px']:.2f} -> {a['all_px']:.2f} px | nose {b['nose_px']:.2f} -> {a['nose_px']:.2f} px | "
              f"tip fwd/up mm {b['offset']['tip']['forward_mm']:+.1f}/{b['offset']['tip']['up_mm']:+.1f} -> {a['offset']['tip']['forward_mm']:+.1f}/{a['offset']['tip']['up_mm']:+.1f}")
    print(f"GATE   {S} silhouette px {rep['views'][S]['profile_px_before']:.1f} -> {rep['views'][S]['profile_px_after']:.1f}, max δ {rep['max_offset_mm']:.1f} mm, {rep['ms']} ms")
