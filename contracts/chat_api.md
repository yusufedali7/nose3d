# Chat API sözleşmesi (v1)

Servis: `chatbot/` · varsayılan adres `http://localhost:8001` · frontend `VITE_CHAT_URL` ile değiştirir.

## POST /chat

```json
{
  "session_id": "web-abc123",
  "lang": "tr",
  "message": "Burun ucunu 5 derece kaldırmak ne demek?",
  "history": [{ "role": "user", "content": "..." }, { "role": "assistant", "content": "..." }],
  "model_context": {
    "model_id": "...",
    "tools": { "tip_rotation": 5.0, "dorsal_hump": -2.0 },
    "units": { "tip_rotation": "deg", "dorsal_hump": "mm" }
  }
}
```

- `history` son 6 mesaj; `model_context` isteğe bağlı, yalnızca varsayılandan farklı araç değerleri. Fotoğraf asla gönderilmez.

Yanıt:

```json
{
  "answer": "…[1]",
  "sources": [{ "n": 1, "id": "nose3d-araclar-uc", "title": "…", "approved_by": "", "status": "TASLAK - hekim onayı bekliyor" }],
  "flags": { "urgent": false, "out_of_scope": false, "handoff_suggested": false, "degraded": false, "filtered": false },
  "actions": [{ "type": "focus_tool", "tool": "tip_rotation", "view": "right90" }],
  "meta": { "provider": "gemini", "ms": 812, "session_id": "web-abc123", "masked": [] }
}
```

- `urgent`: acil metin döndü (kırmızı göster). `handoff_suggested`: "hekiminizle konuşun" notu göster.
- `degraded`: dil modeline ulaşılamadı, cevap bilgi tabanından derlendi.
- `actions.focus_tool`: frontend kamerayı `view` görünümüne çevirir.

## GET /health

`{ "ok": true, "provider": "gemini", "model": "...", "api_key_set": true, "knowledge_chunks": 23 }`
