"""Sohbetle düzenleme (agent): "kemeri 2 mm azalt" gibi komutları burun aracı eylemlerine çevirir.

Akış (main.py /chat içinde, guard_in'den SONRA, RAG'den ÖNCE):
  1. Öneri isteği mi? ("bana en uygun burnu yap") → hiçbir değeri değiştirmeden reddet.
  2. Kural tabanlı Türkçe ayrıştırıcı (API'siz; mock modunda tek yol).
  3. Komut gibi görünüp anlaşılamadıysa ve dil modeli varsa → LLM fonksiyon çağrısı (llm.complete_tools).
  4. Her iki yolun çıktısı da AYNI doğrulamadan geçer: birim kontrolü, cm→mm, step'e yuvarlama, [min, max]'a sıkıştırma.
  5. Cevap sabit şablonla yazılır (LLM'e yazdırılmaz) + actions (set_tool / undo / reset / focus_tool).

Bu modül değerleri kendisi DEĞİŞTİRMEZ; frontend actions'ı App.changeTool / undoChange / resetTools ile uygular.
Sınırlar koddan değil, istekle gelen model_context.tool_specs'ten okunur. Sözleşme: contracts/chat_api.md (v2).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import llm
from .config import Settings
from .model_context import TOOLS
from .textnorm import fold

MINUS = "−"
SIM_NOTE = "Simülasyondur; gerçek sonuç hekiminizin değerlendirmesine bağlıdır."
NO_MODEL = ("Düzenleme için önce modelinizi oluşturun. Model açılınca bana \"kemeri 2 mm azalt\" ya da "
            "\"burun ucunu 5 derece kaldır\" gibi yazabilirsiniz.")
REFUSAL = ("Size özel öneri veremem, bunu hekiminizle konuşun; isterseniz araçları nasıl kullanacağınızı anlatırım. "
           "Belirli bir değişikliği görmek isterseniz \"kemeri 2 mm azalt\" gibi yazabilirsiniz.")
NOT_UNDERSTOOD = ("Bu komutu anlayamadım, hiçbir değeri değiştirmedim. Örnek: \"kemeri 2 mm azalt\", "
                  "\"burun ucunu 5 derece kaldır\", \"kanat tabanını 1,5 mm daralt\", \"geri al\".")
UNDO_TEXT = "Son değişikliği geri aldım."
RESET_TEXT = "Tüm burun araçlarını başlangıç değerine döndürdüm."
ALREADY_RESET = "Tüm araçlar zaten başlangıç değerinde; bir şey değiştirmedim."

DEFAULT_STEP = {"mm": 0.1, "deg": 0.5, "%": 1.0}
SLIGHT = {"mm": 1.0, "deg": 3.0, "%": 10.0}  # "biraz"
UNIT_NAME = {"mm": "mm", "deg": "derece", "%": "yüzde"}

# Değişikliğin yönüne göre geçmiş zamanlı açıklama: (artınca, azalınca)
PAST: dict[str, tuple[str, str]] = {
    "dorsal_hump": ("kemer belirginleştirildi", "kemer azaltıldı"),
    "tip_projection": ("uç öne alındı", "uç geriye alındı"),
    "tip_rotation": ("uç kaldırıldı", "uç indirildi"),
    "tip_width": ("uç genişletildi", "uç inceltildi"),
    "alar_base_width": ("kanat tabanı genişletildi", "kanat tabanı daraltıldı"),
    "dorsal_width": ("sırt genişletildi", "sırt daraltıldı"),
    "radix": ("kök öne alındı", "kök geriye alındı"),
    "nose_length": ("burun uzatıldı", "burun kısaltıldı"),
    "columella": ("köprü daha görünür", "köprü daha az görünür"),
    "alar_flare": ("kanatlar açıldı", "kanatlar toplandı"),
    "deviation": ("eğrilik düzeltmesi artırıldı", "eğrilik düzeltmesi azaltıldı"),
    "supratip": ("uç üstü dolgunlaştırıldı", "uç üstü çukurlaştırıldı"),
}


# --------------------------------------------------------------------------- veri tipleri
@dataclass
class ToolSpec:
    id: str
    label: str
    unit: str
    min: float
    max: float
    step: float
    default: float
    value: float


@dataclass
class EditResult:
    answer: str
    actions: list[dict] = field(default_factory=list)
    needs_clarification: bool = False
    refused: bool = False
    via: str = "rule"  # rule | sağlayıcı adı (LLM yolu)


@dataclass
class Op:
    """Ayrıştırıcının (kural veya LLM) ürettiği, henüz doğrulanmamış tek işlem."""
    kind: str  # set | undo | reset | clarify
    tool: str = ""
    mode: str = ""  # relative | absolute | default | extreme
    amount: float | None = None  # relative: işaretli değişim; absolute: hedef
    unit: str = ""  # mm | deg | %  (cm burada mm'ye çevrilmiş olur)
    signed: bool = True  # absolute için: işaret kullanıcıdan mı geldi
    direction: int = 0  # +1 / −1 (yön fiilinden)
    question: str = ""
    llm_ok: bool = False  # anlaşılamadı → LLM denenebilir


# --------------------------------------------------------------------------- yardımcılar
def parse_specs(ctx: dict | None) -> dict[str, ToolSpec]:
    """model_context.tool_specs → {id: ToolSpec}. Bozuk kayıtlar atlanır."""
    out: dict[str, ToolSpec] = {}
    if not ctx:
        return out
    current = ctx.get("tools") or {}
    for raw in ctx.get("tool_specs") or []:
        if not isinstance(raw, dict):
            continue
        try:
            tid = str(raw["id"])
            unit = str(raw.get("unit") or (TOOLS[tid][1] if tid in TOOLS else "mm"))
            lo, hi = float(raw["min"]), float(raw["max"])
            default = float(raw.get("default") or 0.0)
            step = float(raw.get("step") or DEFAULT_STEP.get(unit, 0.1))
            value = raw.get("value")
            value = float(value) if value is not None else float(current.get(tid, default))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(x) for x in (lo, hi, default, step, value)) or lo >= hi or step <= 0:
            continue
        label = str(raw.get("label") or (TOOLS[tid][0] if tid in TOOLS else tid))
        out[tid] = ToolSpec(tid, label, unit, lo, hi, step, default, value)
    return out


def fmt(value: float, unit: str) -> str:
    """−2 mm, +5°, %50 — Türkçe ondalık virgül, gerçek eksi işareti."""
    v = round(value, 3)
    num = f"{abs(v):g}".replace(".", ",")
    if unit == "%":
        return f"%{num}"
    sign = "" if v == 0 else ("+" if v > 0 else MINUS)
    return f"{sign}{num}°" if unit == "deg" else f"{sign}{num} {unit}"


def fmt_bare(value: float, unit: str) -> str:
    """Önceki değer için birimsiz kısa yazım ("0 → −2 mm"); derecede ° kalır."""
    if unit == "deg":
        return fmt(value, unit)
    v = round(value, 3)
    num = f"{abs(v):g}".replace(".", ",")
    return num if v == 0 or unit == "%" else f"{'+' if v > 0 else MINUS}{num}"


def _snap(value: float, spec: ToolSpec) -> float:
    steps = round((value - spec.default) / spec.step)
    return round(spec.default + steps * spec.step, 6)


# --------------------------------------------------------------------------- Türkçe ayrıştırıcı
# Hepsi fold() edilmiş metinde çalışır (küçük harf, ASCII; "−" ve "°" korunur).
_WN = "|".join(sorted(["sifir", "bir", "iki", "uc", "dort", "bes", "alti", "yedi", "sekiz", "dokuz", "on", "yirmi",
                       "otuz", "kirk", "elli", "altmis", "yetmis", "seksen", "doksan", "yuz"], key=len, reverse=True))
_WORD_VALUE = {"sifir": 0, "bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8,
               "dokuz": 9, "on": 10, "yirmi": 20, "otuz": 30, "kirk": 40, "elli": 50, "altmis": 60, "yetmis": 70,
               "seksen": 80, "doksan": 90, "yuz": 100}
# Tek başına başka anlama da gelen kelimeler ("bir de", "uç", "ön", "alt", "yüz"): yalnızca birimle sayı sayılır.
_AMBIGUOUS_WORDS = {"bir", "uc", "on", "alti", "yuz"}
_NUM = re.compile(
    r"(?P<pct>%\s*|(?<![a-z])yuzde\s+)?"
    r"(?P<sign>[+\-−]\s*|(?<![a-z])(?:eksi|arti)\s+)?"
    rf"(?P<num>(?<![a-z0-9.,])\d+(?:[.,]\d+)?(?![0-9])|(?<![a-z])yarim(?![a-z])|(?<![a-z])(?:{_WN})(?:\s+(?:{_WN}))*(?![a-z]))"
    r"(?P<half>\s+bucuk(?![a-z]))?"
    r"(?P<unit>\s*['’]?\s*(?:mm|milimetre\w*|milim\w*|cm|santimetre\w*|santim\w*|derece\w*|°|deg|%)(?![a-z]))?"
)
_TARGET_AFTER = re.compile(r"^\s*['’]?\s*y?[ae](?![a-z])")
_TARGET_UNITS = {"dereceye", "santime", "santimetreye", "milime", "milimetreye"}


@dataclass
class Num:
    value: float
    unit: str | None  # mm | deg | % | None (birimsiz)
    signed: bool
    target: bool  # "...'ye getir/indir" → mutlak hedef
    start: int
    end: int


def _numbers(s: str) -> list[Num]:
    out: list[Num] = []
    for m in _NUM.finditer(s):
        raw = m.group("num")
        unit_raw = (m.group("unit") or "").strip(" '’")
        if raw[0].isdigit():
            value = float(raw.replace(",", "."))
        elif raw == "yarim":
            value = 0.5
        else:
            words = raw.split()
            if len(words) == 1 and words[0] in _AMBIGUOUS_WORDS and not (unit_raw or m.group("half") or m.group("pct")):
                continue
            value = float(sum(_WORD_VALUE[w] for w in words))
        if m.group("half"):
            value += 0.5
        unit: str | None = None
        if m.group("pct") or unit_raw == "%":
            unit = "%"
        elif unit_raw.startswith(("mm", "milim")):
            unit = "mm"
        elif unit_raw.startswith(("cm", "santim")):
            unit, value = "mm", value * 10
        elif unit_raw.startswith(("derece", "deg")) or unit_raw == "°":
            unit = "deg"
        sign = (m.group("sign") or "").strip()
        if sign in ("-", MINUS, "eksi"):
            value = -value
        target = unit_raw in _TARGET_UNITS or bool(_TARGET_AFTER.match(s[m.end():]))
        out.append(Num(value, unit, bool(sign), target, m.start(), m.end()))
    return out


# Emir kipi ekleri: azalt, azaltın, azaltsana, azaltalım, azaltılsın, azaltır mısın, azaltabilir misin, azaltmak istiyorum…
_IMP = (r"(?:[iu]n[iu]z|[iu]n|s[ae]n[ae]|y?[ae]l[iu]m|y[iu]n[iu]z|y[iu]n|[iu]ls[iu]n|[iu]?ns[iu]n|"
        r"[aeiu]?r m[iu]s[iu]n(?:[iu]z)?|y?[ae]b[iu]l[iu]r m[iu]s[iu]n(?:[iu]z)?|m[ae]k ist\w*|m[ae]n[iu]z? ist\w*|)")


@dataclass
class Verb:
    sem: str  # + | - | abs | reset | geri_al | kaldir | al | duzelt
    cls: str  # rot | width | proj | len | ""
    stem: str
    pos: int


def _vx(stem: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z]){stem}{_IMP}(?![a-z])")


# (desen, anlam, sınıf). Sıra önemli: çok kelimeli ifadeler önce, eşleşen kısım metinden silinir.
_VERBS: list[tuple[re.Pattern[str], str, str, str]] = [
    (re.compile(r"(?<![a-z])(?:eski|ilk|onceki|orijinal|baslangic)\w* hal\w* (?:getir|dondur|don|al)\w*"), "reset", "", "eski hal"),
    (re.compile(r"(?<![a-z])(?:orijinal|varsayilan|baslangic)\w*(?: \w+)? (?:getir|dondur|don|al|ayarla)\w*"), "reset", "", "varsayilan"),
    (re.compile(r"(?<![a-z])bastan basla\w*"), "reset", "", "bastan"),
    (_vx("sifirla"), "reset", "", "sifirla"),
    (_vx(r"one c[ie]kar"), "+", "proj", "one cikar"),
    (_vx(r"(?:one|ileri) (?:al|cek)"), "+", "proj", "one al"),
    (_vx(r"geriye (?:al|cek)"), "-", "proj", "geriye al"),
    (_vx(r"geri cek"), "-", "proj", "geri cek"),
    (_vx(r"geri al"), "geri_al", "proj", "geri al"),
    (_vx(r"yukari (?:kaldir|al|cek)"), "+", "rot", "yukari"),
    (_vx(r"asagi (?:indir|al|cek)"), "-", "rot", "asagi"),
    (_vx(r"(?:geri don|iptal et|vazgec)"), "undo", "", "geri don"),
    # 3. tekil emir ("kemer azalsın")
    (re.compile(r"(?<![a-z])(?:azalsin|kisalsin|alcalsin)(?![a-z])"), "-", "", "azalsin"),
    (re.compile(r"(?<![a-z])(?:daralsin|kuculsun|incelsin)(?![a-z])"), "-", "width", "daralsin"),
    (re.compile(r"(?<![a-z])(?:insin|insinler)(?![a-z])"), "-", "rot", "insin"),
    (re.compile(r"(?<![a-z])(?:kalksin|yukselsin)(?![a-z])"), "+", "rot", "kalksin"),
    (re.compile(r"(?<![a-z])(?:genislesin|buyusun)(?![a-z])"), "+", "width", "genislesin"),
    (re.compile(r"(?<![a-z])uzasin(?![a-z])"), "+", "len", "uzasin"),
    (re.compile(r"(?<![a-z])olsun(?:lar)?(?![a-z])"), "abs", "", "olsun"),
    # tek kelimeli fiiller
    (_vx("kaldir"), "kaldir", "rot", "kaldir"),
    (_vx("yukselt"), "+", "rot", "yukselt"),
    (_vx("indir"), "-", "rot", "indir"),
    (_vx("dusur"), "-", "rot", "dusur"),
    (_vx("artir"), "+", "", "artir"),
    (_vx("buyut"), "+", "width", "buyut"),
    (_vx("genislet"), "+", "width", "genislet"),
    (_vx("kalinlastir"), "+", "width", "kalinlastir"),
    (_vx("uzat"), "+", "len", "uzat"),
    (_vx("belirginlestir"), "+", "", "belirginlestir"),
    (_vx("dolgunlastir"), "+", "", "dolgunlastir"),
    (_vx("ac"), "+", "width", "ac"),
    (_vx("azalt"), "-", "", "azalt"),
    (_vx("eksilt"), "-", "", "eksilt"),
    (_vx("alcalt"), "-", "", "alcalt"),
    (_vx("kucult"), "-", "width", "kucult"),
    (_vx("daralt"), "-", "width", "daralt"),
    (_vx("incelt"), "-", "width", "incelt"),
    (_vx("kisalt"), "-", "len", "kisalt"),
    (_vx("topla"), "-", "width", "topla"),
    (_vx("tirasla"), "-", "", "tirasla"),
    (_vx("torpule"), "-", "", "torpule"),
    (_vx("duzelt"), "duzelt", "", "duzelt"),
    (_vx("yap"), "abs", "", "yap"),
    (_vx("ayarla"), "abs", "", "ayarla"),
    (_vx("getir"), "abs", "", "getir"),
    (_vx("cek"), "abs", "", "cek"),
    (_vx("al"), "al", "", "al"),
]

_QUANT = [
    (re.compile(r"(?<![a-z])(?:biraz\w*|hafif\w*|azicik|bir tik|bir miktar|az bir)(?![a-z])"), "slight"),
    (re.compile(r"(?<![a-z])(?:tamamen|sonuna kadar|en (?:fazla|cok|az)|maksimum|maximum|minimum|limite)(?![a-z])"), "extreme"),
    (re.compile(r"(?<![a-z])(?:cok|epey\w*|bayag\w*|baya|fazla\w*|iyice|oldukca|ciddi\w*|bariz)(?![a-z])"), "vague"),
]

# (desen, araç). "uç", "sırt", "burun" fiile göre ayrıca çözülür (aşağıda).
_TOOL_PATTERNS: list[tuple[re.Pattern[str], str]] = [(re.compile(p), t) for p, t in [
    (r"uc ust|supratip", "supratip"),
    (r"kanat\w* taban|burun delik|delik\w* taban|alar base", "alar_base_width"),
    (r"kanat\w* (?:acik|aciklig)|yayvan|alar flare", "alar_flare"),
    (r"kolumella|columella|delikler aras|kopru", "columella"),
    (r"kemer|hump|kambur", "dorsal_hump"),
    (r"(?<![a-z])kok(?:u|unu|un|une|e|te|ten)?(?![a-z])|radix|nasion", "radix"),
    (r"egri|sapma|yamuk|deviasyon|deviation", "deviation"),
    (r"sirt\w* genis|dorsal width", "dorsal_width"),
    (r"uzunlu|(?<![a-z])boy(?:u|unu)?(?![a-z])", "nose_length"),
    (r"kalkik|rotasyon|rotation", "tip_rotation"),
    (r"projeksiyon|projection|cikik", "tip_projection"),
]]
_SIRT = re.compile(r"(?<![a-z])sirt\w*")
_UC = re.compile(r"(?<![a-z])uc(?:u|un|unu|una|ta|tan|lar\w*)?(?![a-z])")
_KANAT = re.compile(r"(?<![a-z])kanat\w*")
_BURUN = re.compile(r"(?<![a-z])(?:burun|burn\w*)")

# Araç adı geçmeden de komut sayılmayan, başka bağlamlarda sık geçen fiiller ("fotoğrafı çek", "ilacı al")
_WEAK_VERBS = {"al", "ac", "topla", "yap", "ayarla", "getir", "cek", "olsun"}

# Öneri isteği ("bana en uygun burnu yap", "ne kadar azaltmalıyım") → hiçbir değer değişmez.
_EDIT_STEMS = r"(?:azalt|kaldir|kisalt|daralt|incelt|genislet|uzat|buyut|kucult|yukselt|indir|dusur|duzelt|al|degistir|yap)"
_REC_ALWAYS = [r"guzellestir", r"ne kadar " + _EDIT_STEMS + r"\w*(?:mal|mel)[iu]",
               r"(?<![a-z])" + _EDIT_STEMS + r"\w*(?:mal|mel)[iu] ?m[iu]y[iu]m", r"ne kadar " + _EDIT_STEMS + r"\w*(?:[ae]y[iu]m|s[ae]m)\b"]
_REC_WORD = re.compile(r"(?<![a-z])(?:en (?:uygun|iyi|guzel|ideal|dogru|dogal)|uygun|ideal|mukemmel|guzel|yakis\w*|"
                       r"bana gore|yuzume gore|sence|oner\w*|tavsiye\w*)(?![a-z])")


def is_recommendation(s: str) -> bool:
    if any(re.search(p, s) for p in _REC_ALWAYS):
        return True
    if not _REC_WORD.search(s):
        return False
    # öneri kelimesi + bir düzenleme emri ("güzel bir burun yap", "bana uygun kemeri ayarla")
    return any(rx.search(s) for rx, sem, _c, _st in _VERBS if sem not in ("reset", "undo"))


@dataclass
class Clause:
    text: str
    nums: list[Num]
    verb: Verb | None
    quant: str
    tool: str | None
    ambiguous: str  # "uc" | "burun" | ""
    command: str  # undo | reset | ""


def _find_verb(s: str) -> tuple[Verb | None, str, str]:
    """İlk (metindeki konuma göre) fiili döndürür; undo/reset komutlarını ayrıca işaretler."""
    found: list[Verb] = []
    work = s
    for rx, sem, cls, stem in _VERBS:
        for m in rx.finditer(work):
            found.append(Verb(sem, cls, stem, m.start()))
            work = work[:m.start()] + " " * (m.end() - m.start()) + work[m.end():]
    found.sort(key=lambda v: v.pos)
    command = ""
    if any(v.sem == "reset" for v in found):
        command = "reset"
    elif any(v.sem == "undo" for v in found):
        command = "undo"
    directional = [v for v in found if v.sem not in ("reset", "undo")]
    return (directional[0] if directional else None), command, work


def _find_tool(s: str, verb: Verb | None, unit: str | None) -> tuple[str | None, str]:
    for rx, tid in _TOOL_PATTERNS:
        if rx.search(s):
            return tid, ""
    cls = verb.cls if verb else ""
    if _SIRT.search(s):
        return ("dorsal_width" if cls == "width" else "dorsal_hump"), ""
    if _UC.search(s):
        if cls == "rot":
            return "tip_rotation", ""
        if cls == "width":
            return "tip_width", ""
        if cls == "proj":
            return "tip_projection", ""
        if unit == "deg":
            return "tip_rotation", ""
        return None, "uc"
    if _KANAT.search(s):
        return ("alar_flare" if verb and verb.stem in ("ac", "topla") else "alar_base_width"), ""
    if cls == "len":
        return "nose_length", ""
    if _BURUN.search(s):
        return None, "burun"
    return None, ""


def _parse_clause(c: str) -> Clause:
    nums = _numbers(c)
    rest = c
    for n in reversed(nums):
        rest = rest[:n.start] + " # " + rest[n.end:]
    quant = ""
    for rx, q in _QUANT:
        if rx.search(rest):
            quant = q
            rest = rx.sub(" ", rest)
            break
    verb, command, _ = _find_verb(rest)
    unit = nums[0].unit if nums else None
    tool, ambiguous = _find_tool(rest, verb, unit)
    return Clause(c, nums, verb, quant, tool, ambiguous, command)


_SPLIT = re.compile(r"\s*[,;]\s+|\s*;\s*|\s+(?:ve|sonra|ardindan|ayrica|ama|bir de|daha sonra|sonrasinda)\s+|\s*\.\s+")


def _direction(verb: Verb, tool: str) -> int:
    if verb.sem == "+":
        return 1
    if verb.sem == "-" or verb.sem == "geri_al":
        return -1
    if verb.sem == "kaldir":  # "kemeri kaldır" = kemeri al; "ucu kaldır" = yukarı
        return -1 if tool == "dorsal_hump" else 1
    if verb.sem == "al":
        return -1 if tool == "dorsal_hump" else 0
    if verb.sem == "duzelt":
        return {"dorsal_hump": -1, "deviation": 1}.get(tool, 0)
    return 0


def rule_parse(s: str) -> tuple[bool, list[Op]]:
    """(komut mu?, işlemler). Komut değilse RAG akışı devam eder."""
    clauses = [_parse_clause(c) for c in _SPLIT.split(s) if c.strip()]
    edit_like = any(
        cl.command
        or (cl.verb and (cl.tool or cl.ambiguous == "uc" or cl.verb.sem == "geri_al" or cl.verb.stem not in _WEAK_VERBS))
        or (cl.tool and cl.nums and cl.nums[0].signed)
        for cl in clauses
    )
    if not edit_like:
        return False, []

    ops: list[Op] = []
    pending: list[Clause] = []  # yalnızca araç adı geçen parçalar ("kemeri ve ucu 2 mm azalt")
    last_tool: str | None = None
    for cl in clauses:
        has_action = bool(cl.verb or cl.command or cl.nums or cl.quant)
        if not has_action:
            if cl.tool or cl.ambiguous:
                pending.append(cl)
            continue
        targets = [*pending, cl]
        pending = []
        if cl.command == "undo" or (cl.command and not cl.tool and not any(p.tool for p in targets[:-1])):
            ops.append(Op(cl.command))
            continue
        for t in targets:
            tool, ambiguous = t.tool, t.ambiguous
            if t is not cl:  # bekleyen araç: bu parçanın fiiline göre yeniden çöz
                tool, ambiguous = _find_tool(t.text, cl.verb, cl.nums[0].unit if cl.nums else None)
            if not tool and not ambiguous and t is cl and last_tool:
                tool = last_tool  # "kemeri 2 mm azalt, sonra 1 mm daha azalt"
            if cl.verb and cl.verb.sem == "geri_al" and not tool and not ambiguous:
                ops.append(Op("undo"))
                continue
            ops.append(_clause_op(cl, tool, ambiguous))
            if tool:
                last_tool = tool
    if pending:  # yalnızca araç adı, fiil yok ("kemer")
        ops.append(Op("clarify", question=NOT_UNDERSTOOD, llm_ok=True))
    return True, ops


def _clause_op(cl: Clause, tool: str | None, ambiguous: str) -> Op:
    num = cl.nums[0] if cl.nums else None
    if not tool:
        if ambiguous == "uc":
            return Op("clarify", question=("Burun ucunda neyi değiştireyim: kalkıklığını (derece), çıkıklığını (mm) ya da "
                                           "genişliğini (mm)? Örn. \"burun ucunu 5 derece kaldır\", \"ucu 1 mm incelt\"."))
        q = ("Hangi bölgeyi kastettiğinizi anlayamadım, hiçbir değeri değiştirmedim. Örn. \"burun sırtını 1 mm daralt\", "
             "\"kanat tabanını 2 mm daralt\", \"burnu 3 mm kısalt\".")
        return Op("clarify", question=q, llm_ok=True)
    if cl.command == "reset":
        return Op("set", tool, mode="default")
    verb = cl.verb
    absolute = bool(verb and verb.sem == "abs") or bool(num and num.target) or (verb is None and num is not None and num.signed)
    direction = _direction(verb, tool) if verb and verb.sem != "abs" else 0
    unit = num.unit if num else None
    if absolute:
        if num is None:
            return Op("clarify", tool=tool, question="__amount__")
        return Op("set", tool, mode="absolute", amount=num.value, unit=unit or "", signed=num.signed, direction=direction)
    if direction == 0:
        return Op("clarify", tool=tool, question="__direction__")
    if num is not None:
        return Op("set", tool, mode="relative", amount=direction * abs(num.value), unit=unit or "", direction=direction)
    if cl.quant == "slight":
        return Op("set", tool, mode="relative", amount=None, unit="slight", direction=direction)
    if cl.quant == "extreme":
        return Op("set", tool, mode="extreme", direction=direction)
    if cl.quant == "vague":
        return Op("clarify", tool=tool, question="__vague__")
    return Op("clarify", tool=tool, question="__amount__")


# --------------------------------------------------------------------------- LLM yolu
LLM_SYSTEM = """Sen nose3d burun simülasyonunun düzenleme ayrıştırıcısısın. Kullanıcının Türkçe komutunu fonksiyon çağrısına çevir.
Kurallar:
- YALNIZCA kullanıcının AÇIKÇA istediği değişikliği yap. Miktar söylenmediyse veya belirsizse ("çok", "epey") ask_clarification çağır; miktar uydurma.
- Öneri, "en uygun/güzel burun", "ne kadar azaltmalıyım" gibi isteklerde hiçbir şeyi değiştirme: ask_clarification çağır.
- relative: amount işaretli değişimdir (azaltma/kısaltma/daraltma/indirme negatif). absolute: amount hedef değerdir.
- unit: mm, cm, deg (derece) veya %. Açı aracına mm verilirse ask_clarification çağır.
- "geri al" → undo; "hepsini sıfırla" → reset.
Araçlar (id · ad · birim · şu anki değer · sınır · +değer anlamı / −değer anlamı):
{tools}"""


def llm_tool_schemas(specs: dict[str, ToolSpec]) -> list[dict]:
    return [
        {"name": "set_tools", "description": "Kullanıcının açıkça istediği burun aracı değişikliklerini uygular.",
         "parameters": {"type": "object", "properties": {"edits": {"type": "array", "items": {
             "type": "object",
             "properties": {
                 "tool": {"type": "string", "enum": sorted(specs)},
                 "mode": {"type": "string", "enum": ["relative", "absolute"]},
                 "amount": {"type": "number", "description": "relative: işaretli değişim; absolute: hedef değer"},
                 "unit": {"type": "string", "enum": ["mm", "cm", "deg", "%"]},
             },
             "required": ["tool", "mode", "amount", "unit"]}}}, "required": ["edits"]}},
        {"name": "undo", "description": "Son değişikliği geri alır.", "parameters": {"type": "object", "properties": {}}},
        {"name": "reset", "description": "Tüm araçları başlangıç değerine döndürür.",
         "parameters": {"type": "object", "properties": {}}},
        {"name": "ask_clarification", "description": "Komut belirsizse, miktar yoksa veya öneri isteniyorsa kullanıcıya soru sorar.",
         "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}},
    ]


def _llm_system(specs: dict[str, ToolSpec]) -> str:
    rows = []
    for s in specs.values():
        plus, minus = (TOOLS[s.id][3], TOOLS[s.id][4]) if s.id in TOOLS else ("", "")
        rows.append(f"- {s.id} · {s.label} · {s.unit} · {s.value:g} · [{s.min:g}, {s.max:g}] · + {plus} / − {minus}")
    return LLM_SYSTEM.format(tools="\n".join(rows))


def llm_parse(settings: Settings, message: str, specs: dict[str, ToolSpec]) -> list[Op]:
    calls = llm.complete_tools(settings, _llm_system(specs), [{"role": "user", "content": message}], llm_tool_schemas(specs))
    ops: list[Op] = []
    for call in calls:
        name, args = call.get("name"), call.get("arguments") or {}
        if name == "undo":
            ops.append(Op("undo"))
        elif name == "reset":
            ops.append(Op("reset"))
        elif name == "ask_clarification":
            q = str(args.get("question") or "").strip()[:300]
            ops.append(Op("clarify", question=q or NOT_UNDERSTOOD))
        elif name == "set_tools":
            for e in args.get("edits") or []:
                try:
                    tool, mode, amount = str(e["tool"]), str(e["mode"]), float(e["amount"])
                    unit = str(e.get("unit") or "")
                except (KeyError, TypeError, ValueError):
                    ops.append(Op("clarify", question=NOT_UNDERSTOOD))
                    continue
                if not math.isfinite(amount) or mode not in ("relative", "absolute") or unit not in ("mm", "cm", "deg", "%", ""):
                    ops.append(Op("clarify", question=NOT_UNDERSTOOD))
                    continue
                if unit == "cm":
                    unit, amount = "mm", amount * 10
                ops.append(Op("set", tool, mode=mode, amount=amount, unit=unit, signed=True,
                              direction=(1 if amount > 0 else -1)))
        else:
            ops.append(Op("clarify", question=NOT_UNDERSTOOD))
    return ops or [Op("clarify", question=NOT_UNDERSTOOD)]


# --------------------------------------------------------------------------- doğrulama + cevap
def _clarify_text(op: Op, specs: dict[str, ToolSpec]) -> str:
    spec = specs.get(op.tool)
    if op.question and not op.question.startswith("__"):
        return op.question
    if not spec:
        return NOT_UNDERSTOOD
    u = UNIT_NAME.get(spec.unit, spec.unit)
    rng = f"(sınır: {fmt(spec.min, spec.unit)} … {fmt(spec.max, spec.unit)})"
    if op.question == "__direction__":
        return f"{spec.label} artsın mı, azalsın mı? Örn. \"{spec.label.lower()} 1 {u} azalt\". Hiçbir değeri değiştirmedim."
    if op.question == "__vague__":
        return f"\"Çok\" ne kadar, emin olamadım. {spec.label} için bir sayı yazar mısınız? {rng}"
    return f"{spec.label} ne kadar değişsin? Sayıyla yazın (ör. \"2 {u}\") ya da \"biraz\" deyin. {rng}"


def _validate(op: Op, specs: dict[str, ToolSpec], values: dict[str, float]) -> tuple[float | None, float | None, str]:
    """(yeni değer, istenen değer, soru). Soru doluysa hiçbir şey uygulanmaz."""
    spec = specs.get(op.tool)
    if spec is None:
        return None, None, "Bu araç şu an modelinizde yok; hiçbir değeri değiştirmedim. " + NOT_UNDERSTOOD.split(". ", 1)[1]
    current = values[spec.id]
    u = UNIT_NAME.get(spec.unit, spec.unit)
    if op.unit and op.unit != "slight" and op.unit != spec.unit:
        hint = ""
        if spec.id == "tip_rotation" and op.unit == "mm":
            hint = " Ucu öne ya da geriye almak için \"ucu 2 mm öne çıkar\" yazabilirsiniz."
        return None, None, (f"{spec.label} {u} ile ayarlanıyor, {UNIT_NAME.get(op.unit, op.unit)} ile değil. "
                            f"Ne kadar {u} değişsin?{hint} Hiçbir değeri değiştirmedim.")
    if op.mode == "default":
        requested = spec.default
    elif op.mode == "extreme":
        requested = spec.max if op.direction > 0 else spec.min
    elif op.mode == "absolute":
        requested = float(op.amount or 0.0)
        if not op.signed and requested != 0:
            if spec.min >= spec.default:  # yalnızca + yönlü araç (eğrilik)
                pass
            elif current != spec.default:
                requested = math.copysign(abs(requested), current - spec.default)
            elif op.direction:
                requested = op.direction * abs(requested)
            else:
                return None, None, (f"{spec.label}: {fmt(abs(requested), spec.unit)} mi, {fmt(-abs(requested), spec.unit)} mi "
                                    f"olsun? İşaretiyle yazın (ör. \"{MINUS}{abs(requested):g} {u} yap\") ya da \"azalt/artır\" deyin.")
    else:
        delta = op.amount if op.amount is not None else op.direction * SLIGHT.get(spec.unit, 1.0)
        requested = current + float(delta)
    requested = _snap(requested, spec)
    new = min(max(requested, spec.min), spec.max)
    return round(new, 6), requested, ""


def apply_ops(ops: list[Op], specs: dict[str, ToolSpec], via: str = "rule") -> EditResult:
    clarifications = [op for op in ops if op.kind == "clarify"]
    if clarifications:
        return EditResult(_clarify_text(clarifications[0], specs), [], needs_clarification=True, via=via)

    values = {tid: s.value for tid, s in specs.items()}
    actions: list[dict] = []
    lines: list[str] = []
    last_tool = ""
    for op in ops:
        if op.kind == "undo":
            actions.append({"type": "undo"})
            lines.append(UNDO_TEXT)
            continue
        if op.kind == "reset":
            if all(abs(values[t] - specs[t].default) < 1e-9 for t in values):
                lines.append(ALREADY_RESET)
                continue
            values = {tid: s.default for tid, s in specs.items()}
            actions.append({"type": "reset"})
            lines.append(RESET_TEXT)
            continue
        new, requested, question = _validate(op, specs, values)
        if question:  # tek bir doğrulama hatası bile → hiçbir şey uygulanmaz
            return EditResult(question, [], needs_clarification=True, via=via)
        spec = specs[op.tool]
        previous = values[spec.id]
        clamped = abs((requested or 0) - new) > 1e-9
        if abs(new - previous) < 1e-9:
            if clamped:
                lines.append(f"{spec.label} zaten sınırda ({fmt(new, spec.unit)}); daha fazla değiştirilemiyor.")
            else:
                lines.append(f"{spec.label} zaten {fmt(new, spec.unit)}; bir şey değiştirmedim.")
            continue
        values[spec.id] = new
        actions.append({"type": "set_tool", "tool": spec.id, "value": new, "previous": previous,
                        "requested": requested, "clamped": clamped})
        plus, minus = PAST.get(spec.id, ("artırıldı", "azaltıldı"))
        meaning = "başlangıç değerine döndü" if op.mode == "default" else (plus if new > previous else minus)
        line = f"{spec.label}: {fmt_bare(previous, spec.unit)} → {fmt(new, spec.unit)} ({meaning})."
        if clamped:
            side = "alt" if new <= spec.min + 1e-9 else "üst"
            line += (f" İstenen {fmt(requested, spec.unit)} sınırın dışında; {spec.label.lower()} için {side} sınır "
                     f"{fmt(new, spec.unit)}, bu değere ayarladım.")
        lines.append(line)
        last_tool = spec.id

    if last_tool:
        view = TOOLS[last_tool][2] if last_tool in TOOLS else "front"
        actions.append({"type": "focus_tool", "tool": last_tool, "view": view})
        lines.append(SIM_NOTE)
    return EditResult("\n".join(lines) or NOT_UNDERSTOOD, actions, via=via)


# "Hedefe benzet" paneli: kullanıcının SEÇTİĞİ hedefe (örnek fotoğraf / referans aralığı) benzetme taslağı.
# Sistem hedef seçmez; "bana en uygun burnu yap" reddi bundan ÖNCE çalışır.
_TARGET_REFERENCE = re.compile(r"standart\w*|referans\w* aralig\w*|referans\w* (?:gore|uydur|getir)|"
                               r"(?:olcu|aralig)\w* (?:uydur|getir|sok)\w*")
_TARGET_PHOTO = re.compile(r"(?:fotograf|foto|resim)\w* (?:gibi|benzet\w*|gore)|ornek (?:fotograf|resim|foto)\w*|"
                           r"(?<![a-z])benzet(?:in|ir misin|sene)?(?![a-z])")
TARGET_TEXT = {
    "reference": ("\"Hedefe benzet\" panelini Referans aralıkları sekmesiyle açtım. Kadın/erkek ön ayarını seçip taslak "
                  "hesaplayın; önizleyip onaylarsanız uygulanır. Değerleri ben hesaplamıyorum. Aralıklar hekim onayı "
                  "bekleyen taslaktır; kararı hekiminizle verin."),
    "photo": ("\"Hedefe benzet\" panelini Örnek fotoğraf sekmesiyle açtım. Hedef kişinin ön, sağ 45° ve sol 45° "
              "fotoğraflarını yükleyip taslak hesaplayın; önizleyip onaylarsanız uygulanır. Yalnızca burun ölçümleri "
              "kullanılır, fotoğraflar saklanmaz. Kararı hekiminizle verin."),
}


def target_intent(s: str) -> str | None:
    if _TARGET_REFERENCE.search(s):
        return "reference"
    if _TARGET_PHOTO.search(s):
        return "photo"
    return None


def _llm_available(settings: Settings) -> bool:
    return settings.provider != "mock" and (bool(settings.api_key) or settings.provider == "ollama")


# Örnek vakayı uygulama: "kemer alma vakasını uygula", "burun ucu kaldırma gibi yap". Değerler vakanınkiyle aynıdır
# (frontend "Referansı modelime uygula" ile aynı kural: mutlak değer, araç sınırına sıkıştırılır). Sistem vaka SEÇMEZ.
_CASE_VERB = re.compile(r"(?<![a-z])(?:uygula\w*|yap\w*|gibi|olsun|sec\w*|getir\w*|dene\w*)")
_CASE_WORD = re.compile(r"(?<![a-z])(?:vaka\w*|ornek\w*|referans\w*)")


def _case_words(title: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", fold(title)) if len(w) >= 3 and w not in {"burun", "ve"}]


def find_case(s: str, cases: list[dict]) -> dict | None:
    """Mesajda adı geçen vaka (başlığın tamamı ya da anlamlı kelimelerinin hepsi) + uygulama fiili/vaka kelimesi."""
    if not cases or not (_CASE_VERB.search(s) or _CASE_WORD.search(s)):
        return None
    if _numbers(s) and not _CASE_WORD.search(s):  # "kemeri 2 mm azalt, öyle yap" sayılı komuttur, vaka değil
        return None
    best, best_len = None, 0
    for case in cases:
        title = fold(str(case.get("title", "")))
        words = _case_words(title)
        if not title or not words:
            continue
        hit = title in s or all(re.search(r"(?<![a-z])" + re.escape(w[:max(4, len(w) - 3)]), s) for w in words)
        if hit and len(title) > best_len:
            best, best_len = case, len(title)
    return best


def apply_case(case: dict, specs: dict[str, ToolSpec]) -> EditResult:
    ops = []
    for tid, value in (case.get("changes") or {}).items():
        if tid in specs and isinstance(value, (int, float)) and math.isfinite(value):
            ops.append(Op(kind="set", tool=tid, mode="absolute", amount=float(value), unit=specs[tid].unit, signed=True))
    title = str(case.get("title", "vaka"))
    if not ops:
        return EditResult(f"“{title}” vakasındaki araçlar bu modelde bulunamadı; bir şey değiştirmedim.", [])
    result = apply_ops(ops, specs)
    if result.actions:
        result.answer = f"“{title}” vakası uygulandı:\n" + result.answer
    return result


# Hedef kişiye benzetme: "benzet", "kemer alma kişisine benzet". Frontend seçili hedefi hatırlar; isim geçerse o kişi.
# Değerleri agent hesaplamaz: frontend /target (mode=model) çağırır, sonucu uygular (geri alınabilir).
_BENZET = re.compile(r"(?<![a-z])benze\w*")
_PHOTO_WORD = re.compile(r"(?<![a-z])(?:fotograf|foto|resim)\w*|aralig\w*|aralik\w*")


def target_person_intent(s: str, cases: list[dict]) -> tuple[bool, dict | None]:
    if not _BENZET.search(s) or _PHOTO_WORD.search(s) or _TARGET_REFERENCE.search(s):
        return False, None
    targets = [c for c in cases if c.get("target_model_id")]
    return True, find_case_any(s, targets)


def find_case_any(s: str, cases: list[dict]) -> dict | None:
    best, best_len = None, 0
    for case in cases:
        title = fold(str(case.get("title", "")))
        words = _case_words(title)
        if title and words and (title in s or all(re.search(r"(?<![a-z])" + re.escape(w[:max(4, len(w) - 3)]), s) for w in words)):
            if len(title) > best_len:
                best, best_len = case, len(title)
    return best


def handle(message: str, model_context: dict | None, settings: Settings) -> EditResult | None:
    """Düzenleme komutuysa EditResult; değilse None (RAG akışı devam eder)."""
    s = fold(message)
    if is_recommendation(s):
        return EditResult(REFUSAL, [], refused=True)
    is_target, person = target_person_intent(s, (model_context or {}).get("cases") or [])
    if is_target:
        if not parse_specs(model_context):
            return EditResult(NO_MODEL, [])
        text = (f"“{person['title']}” kişisine benzetiyorum; burun ölçümleri hedefe yaklaştırılacak. " if person
                else "Seçili hedef kişiye benzetiyorum; hedef seçili değilse önce kenardaki listeden seçin. ")
        text += "Simülasyondur; \"Geri al\" ile geri alabilirsiniz. Kararı hekiminizle verin."
        return EditResult(text, [{"type": "target_match", "case_id": person["id"] if person else None}])
    target_mode = target_intent(s)
    if target_mode:  # yalnızca paneli açar; değerleri agent hesaplamaz/uygulamaz
        if not parse_specs(model_context):
            return EditResult(NO_MODEL, [])
        return EditResult(TARGET_TEXT[target_mode], [{"type": "open_target", "mode": target_mode}])
    case = find_case(s, (model_context or {}).get("cases") or [])
    if case is not None:
        specs = parse_specs(model_context)
        if not specs:
            return EditResult(NO_MODEL, [])
        return apply_case(case, specs)
    edit_like, ops = rule_parse(s)
    if not edit_like:
        return None
    specs = parse_specs(model_context)
    if not specs:
        return EditResult(NO_MODEL, [])
    via = "rule"
    if any(op.kind == "clarify" and op.llm_ok for op in ops) and _llm_available(settings):
        try:
            ops = llm_parse(settings, message, specs)
            via = settings.provider
        except llm.LLMError:
            pass  # kural tabanlı soru metni kalır
    return apply_ops(ops, specs, via)


def summarize_for_log(result: EditResult) -> list[dict]:
    return [a for a in result.actions if a.get("type") != "focus_tool"]


__all__ = ["handle", "find_case", "apply_case", "target_person_intent", "rule_parse", "apply_ops", "parse_specs", "is_recommendation", "EditResult", "Op", "ToolSpec",
           "llm_parse", "summarize_for_log"]
