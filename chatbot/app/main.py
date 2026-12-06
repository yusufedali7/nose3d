"""nose3d chatbot servisi — FastAPI.

Çalıştırma (chatbot/ klasöründen):  uvicorn app.main:app --port 8001 --reload
Uç noktalar: GET /health, POST /chat, GET /kb, POST /kb/reload, GET / (test sayfası)
Sözleşme: contracts/chat_api.md
"""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import edit_agent, guard_in, guard_out, llm, model_context, prompts
from .config import ROOT, load_settings
from .kb import KnowledgeBase
from .textnorm import fold, tokens

settings = load_settings()
kb = KnowledgeBase.load(settings.knowledge_dir)
LOG_PATH = ROOT / "logs" / "chat.jsonl"

NO_INFO_TR = "Bu konuda onaylı bilgim yok; en doğrusu hekiminize sormak. Burun estetiği süreci veya simülasyon hakkında başka bir sorunuz varsa yardımcı olurum."
NO_INFO_EN = "I don't have approved information on that; your surgeon is the right person to ask. I'm happy to help with other questions about rhinoplasty or the simulation."
MOCK_NOTE_TR = "(Demo modu: dil modeli bağlı değil, cevap bilgi tabanından derlendi.)"
MOCK_NOTE_EN = "(Demo mode: no language model connected; this answer is taken from the knowledge base.)"
SIM_NOTE_TR = "Simülasyon bir görselleştirmedir; gerçek sonuç kemik, kıkırdak ve cilt yapınıza göre değişir. Bu değerlerin sizin için uygun olup olmadığını hekiminizle konuşun."
SIM_NOTE_EN = "The simulation is a visualisation; the real result depends on your bone, cartilage and skin. Discuss with your surgeon whether these values suit you."
SIM_WORDS = ("simulasyon", "degisiklik", "yaptigim", "kaydir", "model", "arac", "3d", "bu ne demek", "simulation", "slider")

app = FastAPI(title="nose3d chatbot", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ToolSpecIn(BaseModel):
    """Sohbetle düzenleme için araç tanımı (regions.tools + o anki değer). Sınırlar buradan okunur."""
    id: str
    label: str = ""
    unit: str = "mm"
    min: float
    max: float
    step: float | None = None
    default: float = 0.0
    value: float | None = None


class CaseIn(BaseModel):
    """Doktorun örnek vakası (frontend public/cases.json): id, başlık ve araç değerleri."""
    id: str = Field(max_length=80)
    title: str = Field(max_length=120)
    changes: dict[str, float] = Field(default_factory=dict)
    target_model_id: str | None = Field(default=None, max_length=80)  # hedef kişinin modeli (benzet için)


class ModelContext(BaseModel):
    model_id: str | None = None
    tools: dict[str, float] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    tool_specs: list[ToolSpecIn] = Field(default_factory=list)
    cases: list[CaseIn] = Field(default_factory=list, max_length=50)


class ChatRequest(BaseModel):
    session_id: str | None = None
    lang: str = "tr"
    message: str = Field(max_length=2000)
    history: list[Turn] = Field(default_factory=list)
    model_context: ModelContext | None = None


class Source(BaseModel):
    n: int
    id: str
    title: str
    approved_by: str = ""
    status: str = ""


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    flags: dict[str, bool] = Field(default_factory=dict)
    actions: list[dict] = Field(default_factory=list)
    meta: dict = Field(default_factory=dict)


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "provider": settings.provider,
        "model": settings.model if settings.provider != "mock" else None,
        "api_key_set": bool(settings.api_key) or settings.provider in ("mock", "ollama"),
        "knowledge_chunks": len(kb.chunks),
    }


@app.get("/kb")
def list_kb() -> list[dict]:
    return [{"id": c.id, "title": c.title, "lang": c.lang, "approved_by": c.approved_by, "status": c.status} for c in kb.chunks]


@app.post("/kb/reload")
def reload_kb() -> dict:
    global kb
    kb = KnowledgeBase.load(settings.knowledge_dir)
    return {"ok": True, "knowledge_chunks": len(kb.chunks)}


@app.get("/")
def test_page() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


def _log(entry: dict) -> None:
    try:
        LOG_PATH.parent.mkdir(exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _mock_answer(hits, query: str, context_text: str, about_sim: bool, en: bool) -> str:
    parts = []
    if about_sim and context_text:
        parts.append(context_text)
        parts.append(SIM_NOTE_EN if en else SIM_NOTE_TR)
    elif hits:
        body = re.sub(r"^#+ .*$", "", hits[0][0].text, flags=re.M).strip()
        bullets = [ln for ln in body.splitlines() if ln.startswith("- ")]
        q_terms = set(tokens(query))
        matched = [b for b in bullets if q_terms & set(tokens(b.split(":")[0]))]
        para = " ".join(matched[:2]) if matched else body.split("\n\n")[0].replace("\n", " ")
        words = para.split()
        parts.append(" ".join(words[:90]) + ("…" if len(words) > 90 else "") + " [1]")
    parts.append(MOCK_NOTE_EN if en else MOCK_NOTE_TR)
    return "\n\n".join(parts)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    t0 = time.perf_counter()
    lang = (req.lang or "tr")[:2].lower()
    en = lang == "en"
    session = req.session_id or f"anon-{uuid.uuid4().hex[:12]}"
    checked = guard_in.check(req.message, lang)
    actions = model_context.focus_actions(checked.text)
    flags = {"urgent": False, "out_of_scope": False, "handoff_suggested": False, "degraded": False, "filtered": False,
             "needs_clarification": False}

    def done(answer: str, sources: list[Source], provider: str, kind: str | None = None,
             extra: dict | None = None) -> ChatResponse:
        ms = int((time.perf_counter() - t0) * 1000)
        _log({"t": time.time(), "session": session, "lang": lang, "kind": kind or checked.kind, "q": checked.text,
              "sources": [s.id for s in sources], "provider": provider, "flags": flags, "ms": ms, **(extra or {})})
        return ChatResponse(answer=answer, sources=sources, flags=flags, actions=actions,
                            meta={"provider": provider, "ms": ms, "session_id": session, "masked": checked.masked,
                                  "intent": kind or "chat"})

    if checked.fixed_answer:
        flags["urgent"] = checked.kind == "urgent"
        flags["handoff_suggested"] = checked.kind in ("urgent", "medication", "price")
        return done(checked.fixed_answer, [], "rule")

    ctx = req.model_context.model_dump() if req.model_context else None

    # Sohbetle düzenleme: komutsa RAG'e gitmeden cevaplanır (edit_agent.py)
    edit = edit_agent.handle(checked.text, ctx, settings)
    if edit is not None:
        actions = edit.actions
        flags["needs_clarification"] = edit.needs_clarification
        flags["handoff_suggested"] = edit.refused
        return done(edit.answer, [], edit.via, kind="edit",
                    extra={"edit_actions": edit_agent.summarize_for_log(edit), "refused": edit.refused})
    context_text = model_context.describe(ctx)
    folded = fold(checked.text)
    about_sim = bool(ctx) and any(w in folded for w in SIM_WORDS)

    # Arama sorgusu: soru + (simülasyon sorusuysa) değişen araçların adları
    query = checked.text
    if about_sim and ctx:
        changed = [model_context.TOOLS[t][0] for t, v in (ctx.get("tools") or {}).items() if v and t in model_context.TOOLS]
        query += " " + " ".join(changed) + " simülasyon"
    for a in actions:
        query += " " + model_context.TOOLS[a["tool"]][0]
    hits = [(c, s) for c, s in kb.search(query, settings.top_k) if s >= settings.min_score]
    sources = [Source(n=i + 1, id=c.id, title=c.title, approved_by=c.approved_by, status=c.status) for i, (c, _) in enumerate(hits)]

    if not hits and not about_sim:
        flags["out_of_scope"] = True
        flags["handoff_suggested"] = True
        return done(NO_INFO_EN if en else NO_INFO_TR, [], "rule")

    flags["handoff_suggested"] = checked.personal
    history = [{"role": t.role, "content": t.content[:1000]} for t in req.history[-6:]]
    user_msg = prompts.build_user(
        checked.text, [(i + 1, c.title, c.text) for i, (c, _) in enumerate(hits)], context_text if about_sim or ctx else "",
        checked.personal,
    )
    provider = settings.provider
    try:
        answer = llm.complete(settings, prompts.build_system(lang), [*history, {"role": "user", "content": user_msg}])
    except llm.LLMError as e:
        flags["degraded"] = settings.provider != "mock"
        provider = "mock" if settings.provider == "mock" else f"mock (yedek: {e})"[:200]
        answer = _mock_answer(hits, checked.text, context_text, about_sim, en)

    answer, filtered = guard_out.clean(answer, lang)
    flags["filtered"] = filtered
    return done(answer, sources, provider)


@app.exception_handler(Exception)
async def _unhandled(_request, exc: Exception):  # pragma: no cover - son çare
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=500, content={"answer": "Şu anda cevap veremiyorum, lütfen tekrar deneyin.",
                                                  "sources": [], "flags": {"error": True}, "actions": [],
                                                  "meta": {"error": type(exc).__name__}})


__all__ = ["app"]
