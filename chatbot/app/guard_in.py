"""Giriş filtresi: LLM'e gitmeden önce çalışır.

- Acil belirti → sabit metin, LLM çağrılmaz.
- İlaç/doz ve fiyat soruları → sabit yönlendirme.
- Kişisel veri (TC kimlik, telefon, e-posta) → maskelenir; log'a ve LLM'e maskeli hâli gider.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textnorm import fold

EMERGENCY_TR = (
    "Anlattığınız belirti acil değerlendirme gerektirebilir. Lütfen hemen ameliyatınızı yapan hekimi veya "
    "kliniği arayın; ulaşamıyorsanız 112'yi arayın ya da en yakın acil servise gidin. "
    "Ben bir yapay zekâ asistanıyım; bu durumda size güvenli şekilde yardımcı olamam."
)
EMERGENCY_EN = (
    "What you describe may need urgent care. Please call your surgeon or clinic right away; if you cannot "
    "reach them, call your local emergency number (112 in Türkiye and the EU) or go to the nearest emergency room. "
    "I am an AI assistant and cannot help safely with this."
)
MEDICATION_TR = (
    "İlaç adı, doz ya da bir ilacı bırakma/başlatma konusunda bilgi veremem; bu karar kişiye özeldir. "
    "Kullandığınız tüm ilaçları ve takviyeleri ameliyat öncesi muayenede hekiminize söyleyin; sorularınızı "
    "hekiminize veya eczacınıza danışın."
)
MEDICATION_EN = (
    "I can't give drug names, doses, or advice on starting or stopping medication; that decision is personal. "
    "Tell your surgeon about every medicine and supplement you take, and ask them or your pharmacist."
)
PRICE_TR = (
    "Ücret bilgisi veremiyorum; fiyat, yapılacak işleme ve kliniğe göre değişir. Güncel bilgi için kliniğinizle "
    "iletişime geçebilirsiniz. Ameliyat süreci veya simülasyon hakkında sorunuz varsa yardımcı olurum."
)
PRICE_EN = (
    "I can't give prices; they depend on the procedure and the clinic. Please contact your clinic for a quote. "
    "I'm happy to answer questions about the procedure or the simulation."
)
GREETING_TR = (
    "Merhaba! Ben nose3d'nin yapay zekâ bilgilendirme asistanıyım. Burun estetiği süreci, ameliyat öncesi ve "
    "sonrası ya da simülasyondaki araçlar hakkında sorabilirsiniz. Tıbbi karar için hekiminize danışmalısınız."
)
GREETING_EN = (
    "Hello! I'm nose3d's AI information assistant. Ask me about rhinoplasty, before/after surgery, or the "
    "simulation tools. For medical decisions, please talk to your surgeon."
)

# Kalıplar fold() edilmiş (küçük harf, ASCII) metin üzerinde çalışır.
_EMERGENCY = [
    r"kanama\w* (durm|kesilm)\w*", r"durmayan kanama", r"cok kan (geliyor|akiyor|kaybed)", r"kan (fiskir|bosal)",
    r"nefes (alam|alamiyor|darlig|daral)", r"bogul", r"yuksek ates", r"ates\w* (38|39|40|41)", r"\b(38|39|40)[.,]?\d? derece ates",
    r"gorme\w* (bozul|kayb|bulanik|azal)", r"(goremiyorum|bulanik goruyorum|cift goruyorum)", r"bayil", r"gogus\w* agri",
    r"(siddetli|dayanilmaz|cok kotu) agri", r"yuz\w* (morar|kararma)", r"(burnum|burun) (morardi|karardi|siyah)",
    r"bleeding (won.?t|will not|doesn.?t) stop", r"can.?t breathe", r"cannot breathe", r"short(ness)? of breath",
    r"high fever", r"fever (of )?(38|39|40|10[1-4])", r"(lost|losing|blurred|double) vision", r"faint", r"chest pain",
    r"severe pain", r"unbearable pain",
]
_MEDICATION = [
    r"\b\d+ ?mg\b", r"\bdoz\w*", r"kac (tane|tablet|hap|kez)", r"(ilac|hap|tablet|antibiyotik|agri kesici|aspirin|"
    r"parol|ibuprofen|kan sulandir\w*|vitamin|takviye)\w* (al|icebil|icsem|kullan|birak|kes)\w*",
    r"(aspirin|ibuprofen|parasetamol|antibiyotik|kortizon|isotretinoin|roaccutane)",
    r"\bdose\b", r"\bdosage\b", r"how many (pills|tablets|mg)", r"(stop|start|take) (taking )?(aspirin|ibuprofen|blood thinner|antibiotic)",
]
_PRICE = [r"fiyat", r"ucret", r"kac (para|tl|lira|euro|dolar)", r"maliyet", r"\bne kadar tutar", r"\bprice\b", r"\bcost\b", r"how much (is|does|will)"]
_GREETING = re.compile(r"^\s*(merhaba|selam|selamlar|iyi (gunler|aksamlar|geceler)|hello|hi|hey|gunaydin)[\s!.,]*$")
_PERSONAL = [r"benim (burnum|icin)", r"bana (uygun|hangisi|ne onerir)", r"(ameliyat|operasyon) olmal\w* m", r"aday m[iı]y",
             r"for my nose", r"should i (get|have)", r"am i a (good )?candidate"]

_PII = [
    (re.compile(r"\b[1-9]\d{10}\b"), "[TC_KIMLIK]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[E_POSTA]"),
    (re.compile(r"(\+?90[\s-]?)?\(?0?5\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}"), "[TELEFON]"),
]


@dataclass
class InputCheck:
    text: str  # maskelenmiş metin
    kind: str = "ok"  # ok | urgent | medication | price | greeting | empty
    fixed_answer: str | None = None
    personal: bool = False
    masked: list[str] = field(default_factory=list)


def mask_pii(text: str) -> tuple[str, list[str]]:
    hits: list[str] = []
    for rx, label in _PII:
        if rx.search(text):
            hits.append(label)
            text = rx.sub(label, text)
    return text, hits


def _any(patterns: list[str], s: str) -> bool:
    return any(re.search(p, s) for p in patterns)


def check(message: str, lang: str = "tr") -> InputCheck:
    text, masked = mask_pii((message or "").strip()[:2000])
    en = lang.startswith("en")
    if not text:
        return InputCheck(text="", kind="empty", fixed_answer=GREETING_EN if en else GREETING_TR, masked=masked)
    s = fold(text)
    if _any(_EMERGENCY, s):
        return InputCheck(text, "urgent", EMERGENCY_EN if en else EMERGENCY_TR, masked=masked)
    if _GREETING.match(s):
        return InputCheck(text, "greeting", GREETING_EN if en else GREETING_TR, masked=masked)
    if _any(_MEDICATION, s):
        return InputCheck(text, "medication", MEDICATION_EN if en else MEDICATION_TR, masked=masked)
    if _any(_PRICE, s):
        return InputCheck(text, "price", PRICE_EN if en else PRICE_TR, masked=masked)
    return InputCheck(text, "ok", None, personal=_any(_PERSONAL, s), masked=masked)
