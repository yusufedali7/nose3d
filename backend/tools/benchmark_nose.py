"""Gerçek değerli (ground-truth) burun benchmark'ı: RealDenseFace-Ava256 doğrulama deneklerinde bizim fit vs kayıtlı FLAME.

Sahibi: A. Veri: huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256 (CC BY-NC 4.0) — YALNIZCA değerlendirme;
data/benchmark/ altında tutulur (gitignore), ASLA commit edilmez. Kayıtlar standart FLAME 2023 (bizimki 2023 Open),
ikisi de 5023 vertex aynı topoloji → vertex'ler doğrudan karşılaştırılır (prepare bunu kenar uzunluklarıyla doğrular).

Kullanım (backend/ içinden):
    python tools/benchmark_nose.py prepare --n 6          # tar'ı indir → 3 görüntü çıkar → tar'ı sil
    python tools/benchmark_nose.py prepare --n 10 --split train   # ek denekler (hazır olanlar atlanır)
    python tools/benchmark_nose.py run                     # baseline
    python tools/benchmark_nose.py run --variants baseline placement tri --tri-module <yol>/nose_tri.py

prepare: her denek için en nötr kare (‖ifade‖ + çene açısı en küçük) ve kamera dış parametrelerinden kafa çerçevesinde
yaw'ı 0°/+45°/−45°'ye en yakın, göz hizasına yakın kameralar seçilir. Kafa yönü: FLAME şablonunun kayıtlı vertex'lere
rijit hizalanması. +45 = kişinin sağ yanağı görünür (bizim kural).
run: görüntülerden kendi fit'imiz (main.py ile aynı çözücü/küçültme; kendi kameralarımız) → yüz − burun vertex'leriyle
benzerlik hizalaması (Umeyama) → yüz/burun hatası (mm), burun yerleşim ofseti (kafa çerçevesinde x sol / y yukarı /
z ileri), burun uzunluğu / kanat genişliği / uç çıkıklığı / kemer farkları. Varyantlar:
  baseline  : landmark fit'i (bugünkü yol)
  placement : burun bandına rijit öteleme; ofset DİĞER deneklerin ortalamasından (leave-one-out, kendi GT'sini görmez)
  width_const : alar_base_width = diğer 5 deneğin ortalama kanat genişliği hatası (LOO), araç aralığına sınırlı
  width_const_flare : aynısı alar_flare aracıyla
  width_photo : ön fotoğrafta kanat kenarı/iç göz köşesi oranı = mesh oranı olacak alar_base_width (nose_refine)
  width_photo_flare : aynısı alar_flare aracıyla (alare noktalarını doğrudan genişletir)
  pipeline  : /reconstruct'taki refine_nose (NOSE3D_ALAR_FLARE_MM; varsayılan sabit kanat önceli +2 mm)
  tri       : --tri-module ile verilen prototip (MP burun noktası üçgenleme; scratchpad nose_tri)
Kapı (herhangi bir burun değişikliği için): ortalama burun hatası iyileşir VE hiçbir denek > 0.5 mm kötüleşmez.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tools"))

REPO = "LinzhouLi/RealDenseFace-Ava256"
ROOT = BACKEND.parent / "data" / "benchmark" / "ava256"
VIEWS = {"front": 0.0, "right45": 45.0, "left45": -45.0}
GATE_WORSE_MM = 0.5


# ----------------------------------------------------------------------------- geometri yardımcıları
def umeyama(src: np.ndarray, dst: np.ndarray, scale: bool = True):
    """dst ≈ s·R·src + t (en küçük kareler)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = (sig * np.diag(E)).sum() / S.var(0).sum() if scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def head_frame(flame, G: np.ndarray):
    """Kayıtlı vertex'ler (dünya, mm) → (R_head: kafa→dünya, göz ortası dünya). Şablonun yüz maskesiyle rijit hizalama."""
    T = flame.v_template.cpu().numpy().astype(np.float64) * 1000
    face = flame.masks["face"]
    _, R, _ = umeyama(T[face], G[face], scale=False)
    eyes = np.concatenate([flame.masks["left_eyeball"], flame.masks["right_eyeball"]])
    return R, G[eyes].mean(0)


def cam_yaw_pitch(R_head: np.ndarray, eye: np.ndarray, cam: dict) -> tuple[float, float]:
    Rc, tc = np.asarray(cam["R"], float), np.asarray(cam["t"], float)
    C = -Rc.T @ tc
    d = R_head.T @ (C - eye)  # kafa çerçevesinde kamera yönü (x kişinin solu, y yukarı, z ileri)
    return float(np.degrees(np.arctan2(-d[0], d[2]))), float(np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2]))))


# ----------------------------------------------------------------------------- prepare
def prepare(n: int, subjects: list[str] | None, split: str = "validation") -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    from app.flame_model import load_flame

    ROOT.mkdir(parents=True, exist_ok=True)
    sizes = {s.rfilename: s.size for s in HfApi().dataset_info(REPO, files_metadata=True).siblings}
    dl = lambda f: hf_hub_download(REPO, f, repo_type="dataset", local_dir=ROOT)  # noqa: E731
    meta = [f"metadata/images_{split}.parquet", "metadata/cameras.json"]
    for f in meta:
        dl(f)
    obs = pq.read_table(ROOT / meta[0]).to_pylist()
    cams = json.loads((ROOT / meta[1]).read_text())
    allsub = sorted({o["subject_id"] for o in obs})
    if not subjects:  # en küçük tar'lar (indirme boyutu); zaten hazırlananlar atlanır
        done = {p.name for p in ROOT.iterdir() if (p / "gt.json").exists()}
        subjects = sorted((s for s in allsub if s not in done), key=lambda s: sizes[f"Images/{s}.tar"])[:n]
    flame = load_flame(BACKEND / "assets", warmup=False)
    F = np.asarray(flame.faces)
    downloaded = sum(sizes[f] for f in meta)
    kept = 0
    for s in subjects:
        npz_path = dl(f"registrations/{s}.npz")
        downloaded += sizes[f"registrations/{s}.npz"]
        Z = np.load(npz_path)
        # en nötr kare: ifade + çene (pose[6:9]) en küçük
        score = np.linalg.norm(Z["expression"], axis=1) + 10 * np.linalg.norm(Z["pose"][:, 6:9], axis=1)
        by_frame: dict[str, dict] = {}
        for o in obs:
            if o["subject_id"] == s:
                by_frame.setdefault(o["frame_id"], {})[o["camera_id"]] = o
        best = None
        for row in np.argsort(score)[:20]:  # en nötr 20 kareden, kamera açıları en uygun olanı
            fid = str(Z["frame_ids"][row])
            if fid not in by_frame:
                continue
            G = Z["vertices_world"][row].astype(np.float64)
            Rh, eye = head_frame(flame, G)
            angles = {c: cam_yaw_pitch(Rh, eye, cams[s][c]) for c in by_frame[fid]}
            pick, cost = {}, score[row]
            for v, yaw in VIEWS.items():
                c = min(angles, key=lambda k: abs(angles[k][0] - yaw) + 0.5 * abs(angles[k][1]))
                pick[v] = c
                cost += 0.05 * (abs(angles[c][0] - yaw) + 0.5 * abs(angles[c][1]))
            if best is None or cost < best[0]:
                best = (cost, row, fid, pick, angles, G)
        _, row, fid, pick, angles, G = best
        edges = np.linalg.norm(G[F[:, [0, 1, 2]]] - G[F[:, [1, 2, 0]]], axis=2)  # topoloji denetimi
        tar_path = dl(f"Images/{s}.tar")
        downloaded += sizes[f"Images/{s}.tar"]
        out = ROOT / s
        out.mkdir(exist_ok=True)
        with tarfile.open(tar_path, "r:") as tf:
            for v, c in pick.items():
                data = tf.extractfile(by_frame[fid][c]["image_member"]).read()
                (out / f"{v}.jpg").write_bytes(data)
                kept += len(data)
        Path(tar_path).unlink()  # yalnızca 3 görüntü kalır
        gt = {"subject": s, "split": split, "frame_id": fid, "registration_row": int(row), "neutral_score": float(score[row]),
              "cameras": {v: {"camera_id": c, "yaw_deg": angles[c][0], "pitch_deg": angles[c][1], **cams[s][c]}
                          for v, c in pick.items()},
              "vertices_world_mm": G.tolist(), "max_edge_mm": float(edges.max()), "median_edge_mm": float(np.median(edges))}
        (out / "gt.json").write_text(json.dumps(gt), encoding="utf-8")
        kept += (out / "gt.json").stat().st_size
        print(f"{s}: kare {fid} (nötrlük {score[row]:.2f}) | " + " ".join(
            f"{v}={c} yaw {angles[c][0]:+.0f}° pitch {angles[c][1]:+.0f}°" for v, c in pick.items())
            + f" | kenar medyan {np.median(edges):.2f} maks {edges.max():.1f} mm")
    print(f"indirilen toplam {downloaded / 1e6:.0f} MB (tar'lar silindi), diskte kalan görüntü+GT {kept / 1e6:.1f} MB "
          f"+ npz {6 * len(subjects)} MB + metadata")


# ----------------------------------------------------------------------------- run
def load_anchors() -> dict[str, int]:
    return json.loads((BACKEND / "app" / "nose_anchors.json").read_text())["anchors"]


def nose_measures(V: np.ndarray, Rh: np.ndarray, A: dict[str, int]) -> dict[str, float]:
    """mm; V dünya/GT çerçevesinde, Rh kafa→dünya. Çıkıklık/kemer kafanın ileri (z) ekseninde."""
    P = {k: Rh.T @ V[i] for k, i in A.items()}
    return {"length": float(np.linalg.norm(P["nasion"] - P["pronasale"])),
            "alar_width": float(np.linalg.norm(P["alare_l"] - P["alare_r"])),
            "tip_projection": float(P["pronasale"][2] - P["subnasale"][2]),
            "hump": float(P["rhinion"][2] - 0.5 * (P["nasion"][2] + P["pronasale"][2]))}


def fit_subject(flame, lm, folder: Path):
    from app import fit as fit_mod
    from robustness import _server_image

    images = {v: _server_image(folder / f"{v}.jpg") for v in VIEWS}
    dets = {v: d for v, im in images.items() if im is not None and (d := lm.detect(im)) is not None}
    if "front" not in dets:
        raise RuntimeError("ön görüntüde yüz yok")
    t0 = time.perf_counter()
    fit = fit_mod.fit_detections(flame, dets)
    return fit, dets, images, (time.perf_counter() - t0) * 1000


def evaluate(flame, V: np.ndarray, G: np.ndarray, Rh: np.ndarray, A) -> dict:
    face, nose = flame.masks["face"], flame.masks["nose"]
    ref = np.setdiff1d(face, nose)
    s, R, t = umeyama(V[ref], G[ref])
    Va = (s * V @ R.T) + t
    e = np.linalg.norm(Va - G, axis=1)
    off = Rh.T @ (Va[nose].mean(0) - G[nose].mean(0))
    m, mg = nose_measures(Va, Rh, A), nose_measures(G, Rh, A)
    return {"face_mean": float(e[face].mean()), "face_max": float(e[face].max()),
            "nose_mean": float(e[nose].mean()), "nose_max": float(e[nose].max()),
            "offset": off.tolist(), "measures": {k: m[k] - mg[k] for k in m}, "aligned": Va, "sRt": (s, R, t)}


def placement_variant(flame, V: np.ndarray, res_base: dict, offset_head_mm: np.ndarray, Rh: np.ndarray) -> np.ndarray:
    """Burun bandına (halka ağırlıklı) rijit öteleme: hizalanmış çerçevedeki −ofset, bizim çerçeveye geri çevrilir."""
    from app.nose_refine import NoseBand

    s, R, _ = res_base["sRt"]
    shift_world = -(Rh @ offset_head_mm)  # GT (mm) çerçevesinde
    shift_ours = R.T @ shift_world / s  # bizim çerçeve (metre ölçeği)
    band = NoseBand(flame, V, flame.masks["nose"])
    out = V.copy()
    out[band.idx] += band.w[:, None] * shift_ours[None]
    return out


def run(variants: list[str], tri_module: Path | None, only: list[str] | None) -> int:
    from app.fit import _models

    flame, lm = _models(BACKEND / "assets")
    A = load_anchors()
    subjects = sorted(p for p in ROOT.iterdir() if (p / "gt.json").exists())
    if only:
        subjects = [p for p in subjects if p.name in only]
    tri = None
    if "tri" in variants:
        if tri_module is None:
            raise SystemExit("--tri-module gerekli (scratchpad nose_tri/nose_tri.py)")
        spec = importlib.util.spec_from_file_location("nose_tri", tri_module)
        tri = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(tri_module.parent))
        spec.loader.exec_module(tri)
        idx = json.loads((tri_module.parent / "mp_nose_idx.json").read_text())
    base_rows = {}
    per = {v: {} for v in variants}
    for p in subjects:
        gt = json.loads((p / "gt.json").read_text())
        G = np.asarray(gt["vertices_world_mm"])
        Rh, _ = head_frame(flame, G)
        fit, dets, images, fit_ms = fit_subject(flame, lm, p)
        base = evaluate(flame, fit.vertices, G, Rh, A)
        base_rows[p.name] = (fit, dets, G, Rh, base, fit_ms, images)
        print(f"{p.name}: fit {fit_ms:.0f} ms, yaw " + " ".join(f"{v} {c.yaw_deg:+.0f}" for v, c in fit.cameras.items()))
    offsets = {k: np.asarray(r[4]["offset"]) for k, r in base_rows.items()}
    for name, (fit, dets, G, Rh, base, fit_ms, images) in base_rows.items():
        for v in variants:
            t0 = time.perf_counter()
            extra = ""
            if v == "baseline":
                res = base
            elif v == "placement":
                loo = np.mean([o for k, o in offsets.items() if k != name], 0)
                res = evaluate(flame, placement_variant(flame, fit.vertices, base, loo, Rh), G, Rh, A)
                extra = f"LOO ofset {np.round(loo, 1).tolist()}"
            elif v in ("width_const", "width_const_flare"):  # A: diğer 5 deneğin ortalama kanat hatası (LOO)
                from app.nose_regions import TOOLS, apply_tools, build_nose_regions

                tool = "alar_flare" if v.endswith("flare") else "alar_base_width"
                loo = np.mean([base_rows[k][4]["measures"]["alar_width"] for k in base_rows if k != name])
                spec = next(t for t in TOOLS if t.id == tool)
                val = float(np.clip(-loo / (base["sRt"][0] * 1e-3), spec.min, spec.max))  # GT mm → fit çerçevesi mm
                regions = build_nose_regions(fit.vertices, np.asarray(flame.faces))
                res = evaluate(flame, apply_tools(fit.vertices, regions, {tool: val}), G, Rh, A)
                extra = f"{tool} {val:+.2f} (LOO hedef {-loo:+.1f} mm)"
            elif v in ("width_photo", "width_photo_flare"):  # B: ön fotoğraftaki kanat/göz oranı
                from app.nose_refine import width_from_photo

                rep = {}
                tool = "alar_flare" if v.endswith("flare") else "alar_base_width"
                V1 = width_from_photo(flame, fit.vertices, fit.cameras["front"], images["front"],
                                      dets["front"].points478, tool=tool, report=rep)
                res = evaluate(flame, V1, G, Rh, A)
                extra = (f"{tool} {rep['value_mm']:+.2f} (ham {rep['raw_mm']:+.2f}) oran foto {rep['photo_ratio']:.3f}"
                         f" MP {rep['mp_ratio']:.3f} mesh {rep['mesh_ratio_before']:.3f}→{rep['mesh_ratio_after']:.3f}")
            elif v == "pipeline":  # /reconstruct'taki nose adımı birebir (refine_nose, bayraklar ortamdan)
                from app.nose_refine import refine_nose

                rep = {}
                res = evaluate(flame, refine_nose(flame, fit, images, flame.masks["nose"], dets=dets, report=rep), G, Rh, A)
                extra = f"alar_flare {rep.get('alar_flare_mm', 0):+.1f} mm (fit birimi {rep.get('alar_flare_fit_units', 0):+.2f})"
            elif v in ("dense", "pipeline_dense"):  # main.py sırası: fit → dense_fit.refit (yedek: temel fit) → refine_nose
                from app import dense_fit
                from app.nose_refine import refine_nose

                dense = dense_fit.refit(flame, dets, images, fit)
                fit_d = fit if dense is None else dense
                if v == "dense":
                    V1 = fit_d.vertices
                else:
                    V1 = refine_nose(flame, fit_d, images, flame.masks["nose"], dets=dets, report={})
                res = evaluate(flame, V1, G, Rh, A)
                res["dense_fallback"] = dense is None
                extra = "YEDEK (temel fit)" if dense is None else "px " + "/".join(f"{p:.1f}" for p in dense.px_error.values())
            elif v == "tri":
                rep: dict = {}
                V1 = tri.refine(flame, fit.vertices, dets, fit.cameras, idx, report=rep)
                res = evaluate(flame, V1, G, Rh, A)
                extra = f"nokta {rep.get('n_used')}"
            else:
                raise SystemExit(f"bilinmeyen varyant {v}")
            res["ms"] = (time.perf_counter() - t0) * 1000 if v != "baseline" else 0.0
            res["extra"] = extra
            per[v][name] = res
    report = {}
    for v in variants:
        rows = per[v]
        print(f"\n### {v}\n| denek | yüz ort/maks mm | burun ort/maks mm | yerleşim x/y/z mm | uzunluk | kanat gen. | uç çıkık. | kemer | ek ms | not |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for k, r in rows.items():
            m = r["measures"]
            print(f"| {k} | {r['face_mean']:.2f} / {r['face_max']:.1f} | {r['nose_mean']:.2f} / {r['nose_max']:.1f} | "
                  + "/".join(f"{x:+.1f}" for x in r["offset"])
                  + f" | {m['length']:+.1f} | {m['alar_width']:+.1f} | {m['tip_projection']:+.1f} | {m['hump']:+.1f} | {r['ms']:.0f} | {r['extra']} |")
        if "baseline" in per and v != "baseline":
            print("kanat genişliği hatası önce → sonra (mm): " + ", ".join(
                f"{k[-6:]} {per['baseline'][k]['measures']['alar_width']:+.1f}→{r['measures']['alar_width']:+.1f}" for k, r in rows.items()))
        nm = np.mean([r["nose_mean"] for r in rows.values()])
        off = np.array([r["offset"] for r in rows.values()])
        mabs = {q: np.mean([abs(r["measures"][q]) for r in rows.values()]) for q in ("length", "alar_width", "tip_projection", "hump")}
        print(f"| **ortalama** | {np.mean([r['face_mean'] for r in rows.values()]):.2f} | **{nm:.2f}** | "
              + "/".join(f"{x:+.1f}" for x in off.mean(0)) + f" (std {'/'.join(f'{x:.1f}' for x in off.std(0))}) | "
              + " | ".join(f"|{mabs[q]:.1f}|" for q in mabs) + " | | |")
        gtm = {k: nose_measures(base_rows[k][2], base_rows[k][3], A) for k in rows}
        spread = {q: np.std([gtm[k][q] + r["measures"][q] for k, r in rows.items()]) / max(np.std([gtm[k][q] for k in rows]), 1e-9)
                  for q in mabs}
        print("denekler arası yayılım tahmin/GT: " + ", ".join(f"{q} {s:.2f}" for q, s in spread.items()))
        if any("dense_fallback" in r for r in rows.values()):
            print(f"dense_fit yedeği (temel fit korundu): {sum(r['dense_fallback'] for r in rows.values())}/{len(rows)}")
        report[v] = {k: {kk: vv for kk, vv in r.items() if kk not in ("aligned", "sRt")} for k, r in rows.items()}
    for v, ref in (("dense", "baseline"), ("pipeline_dense", "pipeline")):
        if v in per and ref in per:
            d = {k: per[v][k]["nose_mean"] - per[ref][k]["nose_mean"] for k in per[ref]}
            print(f"\n{v} vs {ref}: ortalama burun {np.mean([per[ref][k]['nose_mean'] for k in d]):.2f} → "
                  f"{np.mean([per[v][k]['nose_mean'] for k in d]):.2f} mm; > 0.3 mm kötüleşen {sum(x > 0.3 for x in d.values())}/{len(d)}, "
                  f"> 0.3 mm iyileşen {sum(x < -0.3 for x in d.values())}/{len(d)}; denek başına "
                  + ", ".join(f"{k[-6:]} {x:+.2f}" for k, x in d.items()))
    ok = True
    if "baseline" in variants:
        b = per["baseline"]
        for v in variants:
            if v == "baseline":
                continue
            d = {k: per[v][k]["nose_mean"] - b[k]["nose_mean"] for k in b}
            better = np.mean([per[v][k]["nose_mean"] for k in b]) < np.mean([b[k]["nose_mean"] for k in b])
            worst = max(d.values())
            passed = better and worst <= GATE_WORSE_MM
            ok &= passed
            print(f"\nKAPI {v}: ortalama burun {'iyileşti' if better else 'KÖTÜLEŞTİ'}, en kötü denek {worst:+.2f} mm "
                  f"(sınır +{GATE_WORSE_MM}) → {'GEÇTİ' if passed else 'KALDI'}")
    out = BACKEND.parent / "debug" / "benchmark_nose"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--n", type=int, default=6)
    pp.add_argument("--subjects", nargs="*")
    pp.add_argument("--split", choices=["validation", "train"], default="validation")
    pr = sub.add_parser("run")
    pr.add_argument("--variants", nargs="+", default=["baseline"])
    pr.add_argument("--tri-module", type=Path)
    pr.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.n, a.subjects, a.split)
        return 0
    return run(a.variants, a.tri_module, a.only)


if __name__ == "__main__":
    sys.exit(main())
