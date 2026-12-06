# API sözleşmesi (v0.0)

> Kaynak: `docs/HACKATHON_PLAN.md` §3.2. Format yalnızca takım kararıyla değişir.
> **Birim metre. Vertex sırası FLAME sırası (5023 vertex). GLB dokusu gömülü.** Y yukarı, Z öne (kameraya doğru).

Taban URL (desktop): `http://localhost:8000`

## `GET /health`

Yanıt `200`:
```json
{ "ok": true, "gpu": "RTX 5060 Ti", "cuda": true }
```
GPU yoksa `"gpu": null, "cuda": false`.

## `POST /check`

İstek: `multipart/form-data`

| Alan | Zorunlu | Tür |
|---|---|---|
| `front` | evet | görüntü (jpg/png) |
| `right45` | evet | görüntü |
| `left45` | evet | görüntü |
| `right90` | hayır | görüntü |
| `left90` | hayır | görüntü |
| `video` | hayır | video (mp4) |

Yanıt `200`:
```json
{
  "ok": false,
  "issues": [
    { "view": "front", "code": "BLUR", "message_tr": "Fotoğraf bulanık. Lütfen sabit tutarak yeniden çekin." }
  ]
}
```
- `code` ∈ `NO_FACE | BLUR | POSE | DARK | SMALL_FACE`
- `view` ∈ `front | right45 | left45 | right90 | left90 | video`
- Zorunlu alan eksikse `422` (FastAPI doğrulama hatası).

```bash
curl -F front=@front.jpg -F right45=@right45.jpg -F left45=@left45.jpg http://localhost:8000/check
```

## `POST /reconstruct`

İstek: `/check` ile aynı multipart alanlar. `video` (isteğe bağlı, mp4/mov): yüklenirse her zaman işlenir;
fotoğrafların kapsamadığı açılardan en fazla 6 kare fit'e ek görünüm olarak girer (video bonusu), doku yalnızca
fotoğraflardan üretilir. Video kullanılamazsa istek yine başarılı olur ve `warnings` içine
`"Video kullanılamadı, sadece fotoğraflar kullanıldı"` eklenir.

Yanıt `200`:
```json
{
  "model_id": "20261205-153000-ab12cd",
  "glb_url": "/outputs/20261205-153000-ab12cd/head.glb",
  "nose_regions_url": "/outputs/20261205-153000-ab12cd/nose_regions.json",
  "elapsed_ms": 42000,
  "steps_ms": { "check": 300, "landmarks": 900, "video": 400, "fit": 25000, "nose": 8000, "texture": 6000, "export": 1800 },
  "warnings": []
}
```
- `glb_url` ve `nose_regions_url` sunucuya göre görelidir (taban URL'ye eklenir).
- `nose_regions.json` biçimi: [`nose_regions.schema.json`](nose_regions.schema.json).
- `steps_ms` anahtarları: `check`, `landmarks`, `video`, `fit`, `nose`, `texture`, `export` (`video` video yoksa 0).

```bash
curl -F front=@front.jpg -F right45=@right45.jpg -F left45=@left45.jpg http://localhost:8000/reconstruct
curl -F front=@front.jpg -F right45=@right45.jpg -F left45=@left45.jpg -F video=@video.mp4 http://localhost:8000/reconstruct
```

## `GET /outputs/<model_id>/...`

Statik dosyalar: `head.glb`, `nose_regions.json`, `debug/*.png`. Kaynak klasör: `backend/outputs/<model_id>/`.

## `POST /target` — Hedefe benzet (DENEYSEL, arayüzde yalnızca doktor rolü)

Araç değerleri **taslağı** döner; sunucu hiçbir şey uygulamaz ve saklamaz. Özellik bayrağı `NOSE3D_TARGET_ENABLED=0` → 404;
`NOSE3D_TARGET_PHOTO=0` → `photo` 501. `photo`: hedef fotoğraflar `/reconstruct` ile aynı fit + ölçekten geçer, ölçümler
hedef mesh'ten alınır (iki mesh aynı tanımla; bir tarafta güvenilmez ölçüm hedefe katılmaz).
Ayrıntı ve ölçüm tanımları: `docs/target_match.md`.

`multipart/form-data`:

| Alan | Tip | Not |
| --- | --- | --- |
| `model_id` | string | `/reconstruct` çıktısı |
| `mode` | `photo` \| `reference` | |
| `strength` | 0–1 (varsayılan 0.7) | yalnızca `photo`: hedef = mevcut + s·(hedef mesh − mevcut) |
| `preset` | `female` \| `male` | yalnızca `reference` |
| `current_values` | JSON nesnesi | o anki araç değerleri `{id: değer}` |
| `consent` | `true` | `photo` için zorunlu ("fotoğrafı kullanma hakkım var") |
| `front`, `right45`, `left45` | dosya | `photo` için zorunlu; `right90`, `left90` isteğe bağlı. Fotoğraflar ve hedef mesh **yalnızca bellekte işlenir**, diske yazılmaz, loglanmaz |

Yanıt:

```json
{
  "tools": { "dorsal_hump": -1.8, "tip_rotation": 4.0, "...": 0 },
  "changed": { "dorsal_hump": { "from": 0, "to": -1.8 } },
  "metrics": [{ "id": "nasolabial_angle", "label": "…", "unit": "deg", "before": 92.1, "after": 99.4,
                "target": 100.0, "reference": 101.2, "reachable": true, "used": true, "excluded": "(varsa) hedef dışı nedeni" }],
  "residual": 0.03, "unreachable": [], "tools_at_limit": [], "warnings": [],
  "used": { "mode": "photo", "strength": 0.7, "source": "photos_reconstruction", "target_metrics": { "…": { "value": 0.57, "reliable": true, "source": "mesh", "reason": "" } } },
  "elapsed_ms": 410,
  "notice": "Bu, hedef fotoğraflardan oluşturulan modelin burun ölçümlerine geometrik bir yaklaşımdır. Tıbbi öneri değildir; …"
}
```

Hatalar (`detail`, Türkçe): 404 model / taban mesh bulunamadı · 400 onay yok, zorunlu fotoğraf eksik, okunamadı · 422 hedef ön
fotoğrafında yüz yok, hedef model oluşturulamadı, hedefte güvenilir ölçüm yok · 501 foto modu kapalı · 503 yüz modeli yüklenemedi. Güvenilmez ölçümler hata değil `warnings`'tir.

`/reconstruct` artık `outputs/<model_id>/base_vertices.npy` (5023×3, metre, araçsız mesh) da yazar; yazılamazsa yalnızca uyarı.

## Değişiklik JSON'u (frontend dışa aktarma, F12)

Sunucuya gönderilmez; tarayıcıda üretilir. Biçimi: [`changes.schema.json`](changes.schema.json).
