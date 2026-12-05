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


def test_person_filter_and_unconfirmed_mapping_is_skipped(tmp_path, monkeypatch):
    touch(tmp_path / "in" / "p01" / "front.jpg")  # sol/sağ eksik → onay sorulur, stdin yok → atlanır
    for v in ("front", "right45", "left45"):
        touch(tmp_path / "in" / "p02" / f"{v}.jpg")
    monkeypatch.setattr(rts, "make_client", lambda api: FakeClient(fail_for="__yok__"))
    monkeypatch.setattr("builtins.input", lambda *_: (_ for _ in ()).throw(EOFError))
    assert rts.main([str(tmp_path / "in"), "--out", str(tmp_path / "o1"), "--person", "p02"]) == 0
    assert rts.main([str(tmp_path / "in"), "--out", str(tmp_path / "o2"), "--person", "p01"]) == 2
