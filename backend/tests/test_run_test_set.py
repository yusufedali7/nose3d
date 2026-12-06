"""scripts/run_test_set.py: dosya adı → görünüm eşlemesi, kişi gruplama, çıktılar (FLAME varlıkları gerekmez)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("run_test_set", ROOT / "scripts" / "run_test_set.py")
rts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rts)


@pytest.mark.parametrize(
    "name, view",
    [
        ("front.jpg", "front"), ("Ön.JPG", "front"), ("on.jpeg", "front"), ("ÖNDEN.png", "front"), ("frontal.heic", "front"),
        ("right45.jpg", "right45"), ("Sağ 45.jpg", "right45"), ("SAG_CAPRAZ.JPEG", "right45"), ("sag-çapraz.png", "right45"),
        ("r45.jpg", "right45"), ("Right_Diagonal.HEIC", "right45"),
        ("left45.jpg", "left45"), ("Sol45.jpg", "left45"), ("sol çapraz.heif", "left45"), ("L45.png", "left45"),
        ("right90.jpg", "right90"), ("Sağ Profil.jpg", "right90"), ("sag_90.JPG", "right90"), ("right-profile.png", "right90"),
        ("left90.jpg", "left90"), ("SOL PROFIL.jpg", "left90"), ("left_profile.heic", "left90"),
        ("video.mp4", "video"), ("Kisi1 donus.MOV", "video"),
        ("sag yan.jpg", "right90"), ("Sol_Yan.JPEG", "left90"), ("sağ yan çapraz.jpg", "right45"),
    ],
)
def test_classify(name, view):
    got, note = rts.classify(Path(name))
    assert got == view, (name, got, note)
    assert note == ""


@pytest.mark.parametrize(
    "name, expect_view, note_part",
    [
        ("sağ.jpg", "right45", "45° varsayıldı"),  # açı yok → 45, ama onay istenir
        ("sol sag.jpg", None, "hem sağ hem sol"),  # ters/çelişkili ad
        ("left_right45.jpg", None, "hem sağ hem sol"),
        ("45.jpg", None, "sağ/sol yok"),
        ("profil.jpg", None, "sağ/sol yok"),
        ("IMG_1234.jpg", None, "tanınmadı"),
        ("notlar.txt", None, "uzantı"),
    ],
)
def test_classify_ambiguous(name, expect_view, note_part):
    view, note = rts.classify(Path(name))
    assert view == expect_view and note_part in note


def test_l_r_letters_need_angle():
    assert rts.classify(Path("r.jpg"))[0] is None  # tek harf, açı yok → tanınmaz
    assert rts.classify(Path("ar45.jpg"))[0] is None  # "ar" bir kelime, r değil


def test_map_views_duplicates_and_missing():
    files = [Path("front.jpg"), Path("sag45.jpg"), Path("right_45.png")]
    mapping, problems = rts.map_views(files)
    assert mapping["front"].name == "front.jpg" and mapping["right45"].name == "sag45.jpg"
    assert any("birden fazla" in p for p in problems)
    assert any("Sol 45°" in p and "eksik" in p for p in problems)


def test_swapped_names_two_rights_no_left():
    # sol fotoğrafa yanlışlıkla "sağ" yazılmış → iki sağ 45, sol yok → onay istenir
    mapping, problems = rts.map_views([Path("on.jpg"), Path("sag45_a.jpg"), Path("sag45_b.jpg")])
    assert "left45" not in mapping and problems


def test_clean_set_has_no_problems():
    mapping, problems = rts.map_views([Path(n) for n in ("Ön.jpg", "Sağ 45.jpg", "Sol 45.jpg", "sag profil.jpg", "video.mp4")])
    assert problems == [] and set(mapping) == {"front", "right45", "left45", "right90", "video"}


def touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_discover_subfolders_natural_order(tmp_path):
    for person in ("kisi10", "kisi2", "kisi1"):
        touch(tmp_path / person / "front.jpg")
    touch(tmp_path / "kisi1" / "notes.txt")  # medya değil, yok sayılır
    people = rts.discover_people(tmp_path)
    assert list(people) == ["kisi1", "kisi2", "kisi10"]
    assert [f.name for f in people["kisi1"]] == ["front.jpg"]


def test_discover_loose_files_grouped_by_prefix(tmp_path):
    for n in ("Ahmet_on.jpg", "Ahmet_sag45.jpg", "Ahmet_sol45.JPG", "Ayse-front.png", "Ayse-right45.png", "Ayse-left45.png"):
        touch(tmp_path / n)
    people = rts.discover_people(tmp_path)
    assert set(people) == {"ahmet", "ayse"}
    mapping, problems = rts.map_views(people["ahmet"])
    assert problems == [] and set(mapping) == {"front", "right45", "left45"}


def test_discover_loose_unprefixed_uses_folder_name(tmp_path):
    for n in ("front.jpg", "right45.jpg", "left45.jpg"):
        touch(tmp_path / "kisi1" / n)
    people = rts.discover_people(tmp_path / "kisi1")
    assert list(people) == ["kisi1"]


def test_changes_json_matches_contract():
    from jsonschema import Draft202012Validator

    schema = json.loads((ROOT / "contracts" / "changes.schema.json").read_text(encoding="utf-8"))
    regions = {"tools": [{"id": "dorsal_hump", "default": 0, "unit": "mm"}, {"id": "tip_rotation", "default": 0, "unit": "deg"}]}
    doc = rts.changes_json("m1", regions)
    assert list(Draft202012Validator(schema).iter_errors(doc)) == []
    assert doc["tools"] == {"dorsal_hump": 0, "tip_rotation": 0}


class FakeClient:
    mode = "SAHTE"

    def __init__(self, fail_for: str):
        self.fail_for, self.calls = fail_for, 0

    def reconstruct(self, files):
        self.calls += 1
        if self.fail_for in str(files["front"]):
            raise RuntimeError("sunucu 500")
        return {"model_id": f"m{self.calls}", "glb_url": "/g", "nose_regions_url": "/n", "elapsed_ms": 1234,
                "steps_ms": {"fit": 900}, "warnings": ["STUB: video henüz kullanılmıyor"]}

    def get(self, path):
        return b"glTF" if path == "/g" else json.dumps({"tools": [{"id": "dorsal_hump", "default": 0, "unit": "mm"}] * 12}).encode()


def test_one_bad_person_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    for person in ("p01", "p02", "p03"):
        for v in ("front", "right45", "left45"):
            touch(tmp_path / "in" / person / f"{v}.jpg")
    monkeypatch.setattr(rts, "make_client", lambda api: FakeClient(fail_for="p02"))
    code = rts.main([str(tmp_path / "in"), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert code == 2  # biri başarısız
    assert "KİŞİ 1/3  ·  p01" in out and "BAŞARILI" in out and "BAŞARISIZ" in out and "sunucu 500" in out
    assert "Atlandı: video henüz kullanılmıyor" in out
    for person in ("p01", "p03"):
        d = tmp_path / "out" / person
        assert (d / "head.glb").read_bytes() == b"glTF"
        assert {"nose_regions.json", "changes.json", "response.json", "timing.json"} <= {p.name for p in d.iterdir()}
    rows = (tmp_path / "out" / "timing.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4 and "error:RuntimeError" in rows[2]


def test_person_filter_and_incomplete_person_is_attempted_not_skipped(tmp_path, monkeypatch, capsys):
    touch(tmp_path / "in" / "p01" / "front.jpg")  # yalnızca ön: zorunlu görünümler eksik → ATLANMAZ, denenir
    for v in ("front", "right45", "left45"):
        touch(tmp_path / "in" / "p02" / f"{v}.jpg")
    monkeypatch.setattr(rts, "make_client", lambda api: FakeClient(fail_for="__yok__"))
    monkeypatch.setattr(rts, "MediaPipeYaw", lambda: None)
    monkeypatch.setattr("builtins.input", lambda *_: (_ for _ in ()).throw(AssertionError("araç soru sormamalı")))
    assert rts.main([str(tmp_path / "in"), "--out", str(tmp_path / "o1"), "--person", "p02"]) == 0
    rts.main([str(tmp_path / "in"), "--out", str(tmp_path / "o2"), "--person", "p01"])
    out = capsys.readouterr().out
    assert "zorunlu görünüm eksik" in out and "eşleme onaylanmadı" not in out and "KİŞİ 1/1  ·  p01" in out


# ----------------------------------------------------------------------------- yaw ile atama
def yaw_table(table):
    """Sahte MediaPipe: dosya adı → yaw (derece) ya da None (yüz yok)."""
    return lambda f: table[f.name]


def names(mapping):
    return {v: f.name for v, f in mapping.items()}


def test_generic_names_assigned_by_yaw():
    files = [Path(f"IMG_{i}.jpg") for i in (1201, 1202, 1203)]
    yaws = {"IMG_1201.jpg": 31.0, "IMG_1202.jpg": 2.0, "IMG_1203.jpg": -29.0}  # sağ45, ön, sol45 (MediaPipe küçük okur)
    m, notes = rts.resolve_views(files, yaw_table(yaws))
    assert names(m) == {"front": "IMG_1202.jpg", "right45": "IMG_1201.jpg", "left45": "IMG_1203.jpg"}
    assert any("yaw ile atandı" in n for n in notes)


def test_whatsapp_names_and_full_set_with_profiles():
    files = [Path(f"WhatsApp Image 2026-12-06 at 12.31.0{i}.jpeg") for i in range(5)]
    yaws = {f.name: y for f, y in zip(files, (55.0, -3.0, 33.0, -58.0, -31.0))}
    m, _ = rts.resolve_views(files, yaw_table(yaws))
    got = names(m)
    assert got["front"].endswith("01.jpeg") and got["right90"].endswith("00.jpeg") and got["right45"].endswith("02.jpeg")
    assert got["left90"].endswith("03.jpeg") and got["left45"].endswith("04.jpeg")


def test_single_file_with_profile_like_yaw_still_fills_required_45():
    files = [Path(n) for n in ("a.jpg", "b.jpg", "c.jpg")]
    m, _ = rts.resolve_views(files, yaw_table({"a.jpg": 1.0, "b.jpg": 58.0, "c.jpg": -30.0}))
    assert names(m)["right45"] == "b.jpg"  # zorunlu 45 isteğe bağlı 90'dan önce dolar, kişi eksik kalmaz


def test_named_files_are_trusted_and_only_unclear_ones_use_yaw():
    files = [Path(n) for n in ("front.jpg", "sag45.jpg", "IMG_77.jpg")]
    m, _ = rts.resolve_views(files, yaw_table({"IMG_77.jpg": -33.0}))  # yalnızca IMG_77 ölçülür (diğerleri KeyError verirdi)
    assert names(m) == {"front": "front.jpg", "right45": "sag45.jpg", "left45": "IMG_77.jpg"}


def test_swapped_sign_one_side_empty_moves_least_certain_file():
    files = [Path(n) for n in ("a.jpg", "b.jpg", "c.jpg")]
    # üç fotoğraf da pozitif ölçüldü (sol fotoğraf yanlış işaretli): sol 45 boş kalmamalı
    m, _ = rts.resolve_views(files, yaw_table({"a.jpg": 2.0, "b.jpg": 36.0, "c.jpg": 24.0}))
    assert m["front"].name == "a.jpg" and {m["right45"].name, m["left45"].name} == {"b.jpg", "c.jpg"}


def test_no_face_files_use_file_order_and_say_so():
    files = [Path(n) for n in ("IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg", "IMG_4.jpg", "IMG_5.jpg")]
    yaws = {"IMG_1.jpg": 1.0, "IMG_2.jpg": 30.0, "IMG_3.jpg": -30.0, "IMG_4.jpg": None, "IMG_5.jpg": None}  # son ikisi profil
    m, notes = rts.resolve_views(files, yaw_table(yaws))
    assert names(m)["right90"] == "IMG_4.jpg" and names(m)["left90"] == "IMG_5.jpg"
    assert any("sağ/sol doğrulanamadı" in n for n in notes)


def test_face_detection_failed_on_required_view_falls_back_to_order():
    files = [Path(n) for n in ("IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg")]
    m, _ = rts.resolve_views(files, yaw_table({"IMG_1.jpg": 0.0, "IMG_2.jpg": None, "IMG_3.jpg": -30.0}))
    assert names(m) == {"front": "IMG_1.jpg", "left45": "IMG_3.jpg", "right45": "IMG_2.jpg"}  # yüz yok → boş zorunlu görünüme


def test_no_mediapipe_means_file_order_never_skipped():
    files = [Path(n) for n in ("IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg")]
    m, notes = rts.resolve_views(files, None)
    assert names(m) == {"front": "IMG_1.jpg", "right45": "IMG_2.jpg", "left45": "IMG_3.jpg"}
    assert any("dosya sırası" in n for n in notes)


def test_too_few_photos_warns_but_still_returns_a_mapping():
    m, notes = rts.resolve_views([Path("IMG_1.jpg"), Path("IMG_2.jpg")], yaw_table({"IMG_1.jpg": 0.0, "IMG_2.jpg": 30.0}))
    assert "front" in m and any("zorunlu görünüm eksik" in n for n in notes)


def test_extra_photos_are_reported_not_fatal():
    files = [Path(f"IMG_{i}.jpg") for i in range(1, 6)]
    yaws = {"IMG_1.jpg": 0.0, "IMG_2.jpg": 33.0, "IMG_3.jpg": 36.0, "IMG_4.jpg": -30.0, "IMG_5.jpg": -34.0}
    m, notes = rts.resolve_views(files, yaw_table(yaws))
    assert {"front", "right45", "left45"} <= set(m) and sum("kullanılmadı" in n for n in notes) == 2


def test_loose_generic_files_are_one_person(tmp_path):
    for n in ("IMG_1201.jpg", "IMG_1202.jpg", "WhatsApp Image 2026-12-06 at 12.31.04.jpeg"):
        touch(tmp_path / n)
    people = rts.discover_people(tmp_path)
    assert list(people) == [tmp_path.name] and len(people[tmp_path.name]) == 3  # her dosya ayrı "kişi" olmamalı


def test_generic_names_end_to_end_run_never_skips(tmp_path, monkeypatch, capsys):
    for n in ("IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg"):
        touch(tmp_path / "in" / "kisi1" / n)
    monkeypatch.setattr(rts, "make_client", lambda api: FakeClient(fail_for="__yok__"))
    monkeypatch.setattr(rts, "MediaPipeYaw", lambda: None)  # MediaPipe yok → dosya sırası
    assert rts.main([str(tmp_path / "in"), "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "BAŞARILI" in out and "dosya sırası" in out and (tmp_path / "out" / "kisi1" / "head.glb").exists()


def test_pick_video_frames_front_and_sides():
    # (yaw, keskinlik, yüz genişliği)
    cands = [(-60.0, 10, 200), (-33.0, 10, 200), (-2.0, 10, 200), (1.5, 9, 200), (30.0, 10, 200), (62.0, 10, 200), (0.0, 1, 200)]
    got = rts.pick_video_frames(cands, ["front", "right45", "left45"])
    assert cands[got["front"]][0] == 1.5 or cands[got["front"]][0] == -2.0  # bulanık 0° kare elendi
    assert cands[got["right45"]][0] == 30.0 and cands[got["left45"]][0] == -33.0
    assert len(set(got.values())) == 3


def test_pick_video_frames_narrow_yaw_uses_extreme_and_skips_missing_side():
    cands = [(-5.0, 10, 200), (0.0, 10, 200), (6.0, 10, 200), (11.0, 10, 200)]
    got = rts.pick_video_frames(cands, ["front", "right45", "left45"])
    assert cands[got["front"]][0] == 0.0 and cands[got["right45"]][0] == 11.0
    assert "left45" not in got  # −8° altı kare yok → uydurulmaz


def test_pick_video_frames_front_prefers_level_head():
    # (yaw, keskinlik, genişlik, pitch): 0° ama 16° aşağı bakan kare yerine 4° yaw, düz bakan kare
    cands = [(0.0, 10, 200, 16.0), (4.0, 10, 200, 2.0), (35.0, 10, 200, 3.0), (-35.0, 10, 200, 3.0)]
    got = rts.pick_video_frames(cands, ["front", "right45", "left45"])
    assert got["front"] == 1
