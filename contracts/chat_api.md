# Chat API sözleşmesi (v2)

v2 = v1 + sohbetle düzenleme (`tool_specs`, `set_tool`/`undo`/`reset` aksiyonları, `needs_clarification`). v1 istemcileri değişmeden çalışır.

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
    "units": { "tip_rotation": "deg", "dorsal_hump": "mm" },
    "tool_specs": [
      { "id": "dorsal_hump", "label": "Burun sırtı kemeri", "unit": "mm", "min": -5, "max": 4, "step": 0.1, "default": 0, "value": -2.0 },
      { "id": "tip_rotation", "label": "Burun ucu kalkıklığı", "unit": "deg", "min": -25, "max": 25, "step": 0.5, "default": 0, "value": 5.0 }
    ]
  }
}
```

- `history` son 6 mesaj; `model_context` isteğe bağlı. Fotoğraf asla gönderilmez.
- `tools`/`units` (v1): yalnızca varsayılandan farklı araç değerleri. Korunur (simülasyon açıklaması bunu kullanır).
- `cases` (isteğe bağlı): doktorun örnek vakaları `[{id, title, changes}]` (frontend `public/cases.json`). "Kemer alma vakasını
  uygula" gibi bir mesajda adı geçen vakanın değerleri `set_tool` olarak döner (mutlak değer, `tool_specs` sınırına sıkıştırılır;
  "Referansı modelime uygula" ile aynı kural). Sayı içeren komutlar ("kemeri 2 mm azalt") vaka sayılmaz. Sistem vaka seçmez.
- `tool_specs` (v2): modeldeki **her** araç için `{id, label, unit, min, max, step, default, value}`; `regions.tools` + o anki değerden doldurulur.
  Sohbetle düzenleme sınırları yalnızca buradan okur. Boşsa/yoksa düzenleme komutlarına "önce modelinizi oluşturun" denir.

Yanıt:

```json
{
  "answer": "…[1]",
  "sources": [{ "n": 1, "id": "nose3d-araclar-uc", "title": "…", "approved_by": "", "status": "TASLAK - hekim onayı bekliyor" }],
  "flags": { "urgent": false, "out_of_scope": false, "handoff_suggested": false, "degraded": false, "filtered": false },
  "actions": [{ "type": "focus_tool", "tool": "tip_rotation", "view": "right90" }],
  "meta": { "provider": "gemini", "ms": 812, "session_id": "web-abc123", "masked": [], "intent": "chat" }
}
```

- `urgent`: acil metin döndü (kırmızı göster). `handoff_suggested`: "hekiminizle konuşun" notu göster.
- `degraded`: dil modeline ulaşılamadı, cevap bilgi tabanından derlendi.
- `needs_clarification` (v2): düzenleme komutu belirsizdi; cevap bir sorudur ve **hiçbir aksiyon yoktur**.
- `meta.intent`: `chat` (bilgi/RAG) veya `edit` (sohbetle düzenleme). `meta.provider`: `rule` = kural tabanlı, aksi hâlde LLM sağlayıcısı.

### Aksiyonlar

| Tip | Alanlar | Frontend ne yapar |
| --- | --- | --- |
| `focus_tool` | `tool`, `view` | Kamerayı `view` görünümüne çevirir |
| `open_target` | `mode` (`photo` \| `reference`) | "Hedefe benzet" panelini ilgili sekmeyle açar; değer hesaplamaz/uygulamaz |
| `set_tool` (v2) | `tool`, `value`, `previous`, `requested`, `clamped` | `changeTool(tool, value)` (geri alma + geçmiş aynı yoldan) |
| `undo` (v2) | — | `undoChange()` |
| `reset` (v2) | — | `resetTools()` |

- `value`: uygulanacak **mutlak** değer (step'e yuvarlanmış, `[min, max]`'a sıkıştırılmış). `previous`: isteğe göre o anki değer.
  `requested`: sıkıştırmadan önceki değer; `clamped: true` ise cevap metni sınırı açıkça söyler.
- Aksiyonlar sırayla uygulanır. Bir mesajda birden fazla `set_tool` olabilir ("kemeri 2 mm azalt ve ucu 5 derece kaldır").
- Bir komutun herhangi bir parçası belirsizse hiçbir `set_tool` dönmez (`needs_clarification: true`).
- Öneri istekleri ("bana en uygun burnu yap", "ne kadar azaltmalıyım") hiçbir değeri değiştirmez; `handoff_suggested: true`.
- Acil/ilaç/fiyat kuralları düzenlemeden önce çalışır.

Örnek düzenleme yanıtı:

```json
{
  "answer": "Burun sırtı kemeri: 0 → −2 mm (kemer azaltıldı).
Simülasyondur; gerçek sonuç hekiminizin değerlendirmesine bağlıdır.",
  "sources": [],
  "flags": { "urgent": false, "out_of_scope": false, "handoff_suggested": false, "degraded": false, "filtered": false, "needs_clarification": false },
  "actions": [
    { "type": "set_tool", "tool": "dorsal_hump", "value": -2.0, "previous": 0.0, "requested": -2.0, "clamped": false },
    { "type": "focus_tool", "tool": "dorsal_hump", "view": "right90" }
  ],
  "meta": { "provider": "rule", "ms": 2, "session_id": "web-abc123", "masked": [], "intent": "edit" }
}
```

## GET /health

`{ "ok": true, "provider": "gemini", "model": "...", "api_key_set": true, "knowledge_chunks": 23 }`
