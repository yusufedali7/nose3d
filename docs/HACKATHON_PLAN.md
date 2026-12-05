# 3D Burun Simülasyonu — Hackathon Ana Planı

> Marmara Bölgesi Yapay Zekâ Hackathonu · Pro Sicht · Sakarya Üniversitesi · 5–6 Aralık 2026
> Bu dosya takımın **tek doğru kaynağıdır** (single source of truth). Plan Ömer'in "3D Nose Hackathon — Team Brief" belgesine dayanır; Yusuf'un araştırma eklemeleri işlenmiştir.
> **Kod dondurma: 6 Aralık 12:30.** Gizli test 12:30–13:00. Sunum 13:30.

---

## 0. Claude Code / Codex için talimat (repo kurulumu)

### 0.1 Claude Code'a yapıştırılacak hazır prompt

```text
Sen bu hackathon takımının repo kurulum ajanısın. Çalışma klasöründeki HACKATHON_PLAN.md dosyasını baştan sona oku; takımın tek doğru kaynağı odur. Sadece repo ve iskelet kuracaksın; fitting, doku ve burun algoritmalarını YAZMA.

Sırayla yap ve her adımın sonunda kısa rapor ver:

1. Ön kontrol: `git --version`, `gh --version`, `gh auth status`, `node --version`, `python --version` çalıştır. gh giriş yapılmamışsa dur ve bana `gh auth login` yapmamı söyle.
2. GitHub reposunu oluştur: adı `nose3d`, şimdilik PRIVATE.
   `gh repo create nose3d --private --description "Fotoğraftan 3D burun simülasyonu — Marmara Yapay Zekâ Hackathonu" --clone`
   Sonra `cd nose3d`.
3. HACKATHON_PLAN.md'yi `docs/HACKATHON_PLAN.md` olarak repoya kopyala.
4. Planın 4. bölümündeki klasör yapısını birebir oluştur. Her klasöre sahibini ve içeriğini anlatan kısa bir README.md koy.
5. Kökte aynı içerikte `CLAUDE.md` ve `AGENTS.md` oluştur (planın 13. bölümündeki şablon). `.claude/skills/` klasörünü boş bir README ile aç.
6. `.gitignore`'u planın 13. bölümündeki listeyle oluştur. FLAME dosyaları, yüz fotoğrafları, model ağırlıkları, data/, backend/assets/, backend/outputs/ asla commit edilmeyecek.
7. Sözleşmeler (planın 3. bölümü):
   - `contracts/api.md`: /health, /check, /reconstruct, /outputs uç noktaları, istek/yanıt örnekleri.
   - `contracts/nose_regions.schema.json` ve `contracts/changes.schema.json`: JSON Schema (draft 2020-12), plandaki örneklerle uyumlu.
8. Backend iskeleti (Python 3.11):
   - `backend/app/main.py`: FastAPI; GET /health, POST /check, POST /reconstruct (multipart: front, right45, left45 zorunlu; right90, left90, video isteğe bağlı), /outputs statik sunumu, CORS, adım başına süre ölçümü iskeleti (`steps_ms`). Gövdeler şimdilik SAHTE veri döndürsün (örnek glb_url, nose_regions_url, elapsed_ms).
   - Planın 4. bölümündeki diğer backend dosyalarını (check.py, landmarks.py, flame_model.py, fit.py, nose_refine.py, scale.py, texture.py, export.py, nose_regions.py, video.py) sadece fonksiyon imzaları, docstring ve `raise NotImplementedError` ile oluştur; her dosyanın başına sahibini (A/B/C/D) yaz.
   - `backend/requirements.txt` (fastapi, uvicorn[standard], python-multipart, mediapipe, opencv-python, numpy, scipy, trimesh, pillow; torch'u YAZMA) ve `backend/requirements-gpu.md` (cu128 PyTorch kurulum komutu ve GPU test komutu).
   - `backend/tests/test_health.py`: /health için pytest.
9. Frontend iskeleti: `frontend/` içinde Vite + React + TypeScript kur (`npm create vite@latest frontend -- --template react-ts`), sonra `npm i three @react-three/fiber @react-three/drei jspdf` ve `npm i -D @types/three`. Planın 4. bölümündeki src alt klasörlerini (upload, viewer, tools, compare, export) oluştur. Ana sayfada OrbitControls'lu bir sahne olsun; `public/sample/head.glb` varsa yüklesin, yoksa bir küp göstersin. Alt bilgide "Bu araç tıbbi karar yerine geçmez." yazsın. `npm run build` hatasız geçmeli.
10. `scripts/run_test_set.py`: argümanlar --in, --out, --url; her kişi klasörü için /reconstruct çağırıp GLB + JSON indirir ve timing.csv yazar (şimdilik sahte yanıtla çalışsın). `scripts/download_assets.md`: FLAME 2023 Open, maskeler, UV şablonu ve MediaPipe face_landmarker.task'ın elle nereye indirileceği.
11. `docs/README_draft.md` (kurulum, donanım, modeller + lisanslar, mimari başlıkları) ve `docs/consent_form_tr.md` (gönüllü onay formu taslağı: fotoğraflar yalnızca bu etkinlikte kullanılır, paylaşılmaz, etkinlik sonunda silinir) oluştur. Kökteki README.md kısa olsun ve docs/'a yönlendirsin.
12. Doğrulama: `pip install -r backend/requirements.txt` ile ayrı bir venv'de backend'i başlat, `curl localhost:8000/health` çalışsın; `pytest backend/tests` geçsin; `cd frontend && npm run build` geçsin. Hata varsa düzelt.
13. İlk commit: "chore: repo iskeleti ve sözleşmeler (v0.0)". `main`'e push et, `v0.0` etiketini oluşturup push et.
14. Dalları oluştur ve push et: `a-fitting`, `b-texture`, `c-viewer`, `d-delivery`.
15. main'i koru: `gh api -X PUT repos/{owner}/nose3d/branches/main/protection` ile PR zorunlu, en az 0 onay, force-push kapalı. Hesap planı private repoda branch protection'a izin vermiyorsa bunu bana söyle ve geç.
16. Ekip arkadaşlarını ekle: bana GitHub kullanıcı adlarını sor, sonra her biri için `gh api -X PUT repos/{owner}/nose3d/collaborators/<kullanici> -f permission=push`.
17. Son raporda: repo URL'si, klasör ağacı (2 seviye), oluşturulan dallar, doğrulama sonuçları ve benim yapmam gereken elle adımlar (FLAME indirme, MediaPipe modeli, collaborator davetlerinin kabulü).

Kurallar: Plan dosyasındaki isimleri, birimleri (metre, Y yukarı, Z öne, FLAME 5023 vertex) ve sözleşmeleri değiştirme. Belirsiz bir şey olursa tahmin etme, bana sor. Hiçbir yüz fotoğrafı, .pkl, .npz, .npy, .pt veya .task dosyasını commit etme.
```

Ön koşullar (prompttan önce bir kez): `gh auth login` ile GitHub'a giriş, `git config --global user.name` / `user.email` ayarlı, Node 20+ ve Python 3.11 kurulu. Teslimde repo herkese açık yapılır veya jüriye erişim verilir: `gh repo edit nose3d --visibility public --accept-visibility-change-consequences`.

### 0.2 Ajanın yapacakları (özet)

Bu dosyayı okuyan kodlama ajanı şunları yapar, **başka bir şey yapmaz**:

0. GitHub CLI ile `nose3d` reposunu oluştur ve klonla.
1. Aşağıdaki **Bölüm 4'teki klasör yapısını** oluştur. Her klasöre kısa bir `README.md` koy (ne içerir, sahibi kim).
2. Kök dizine bu dosyayı `docs/HACKATHON_PLAN.md` olarak koy.
3. Kökte **aynı içerikte** `CLAUDE.md` ve `AGENTS.md` oluştur (Bölüm 13'teki şablon).
4. `.gitignore` oluştur (Bölüm 13'teki liste). **FLAME dosyaları, yüz fotoğrafları, model ağırlıkları asla commit edilmez.**
5. Sözleşme dosyalarını oluştur: `contracts/api.md`, `contracts/nose_regions.schema.json`, `contracts/changes.schema.json` (Bölüm 3).
6. Backend iskeleti: `backend/app/main.py` içinde FastAPI ile `GET /health`, `POST /check`, `POST /reconstruct` uç noktaları — gövdeleri **sahte (stub)** veri döndürsün (ör. örnek GLB yolu, sahte `elapsed_ms`). `backend/requirements.txt` ve `backend/requirements-gpu.md` (cu128 kurulum notu).
7. Frontend iskeleti: `frontend/` içinde Vite + React + TypeScript + three + @react-three/fiber + @react-three/drei; boş bir sahnede `public/sample/head.glb` yükleyen bir görüntüleyici. (GLB yoksa küp göster.)
8. `scripts/run_test_set.py` iskeleti: klasör al → her kişi için `/reconstruct` çağır → GLB + JSON + süre logu yaz.
9. `docs/README_draft.md`: kurulum, donanım, modeller + lisanslar, mimari başlıkları (içi boş başlıklar yeterli).
10. GitHub'da `main` korumalı; dallar: `a-fitting`, `b-texture`, `c-viewer`, `d-delivery`. İlk commit + `v0.0` etiketi.

Ajan **fitting, doku veya burun algoritmalarını bu aşamada yazmaz**; sadece iskelet ve sözleşme kurar. Algoritmalar rol sahiplerinin kendi dallarında yazılır.

---

## 1. Hedef ve puanlama

3 telefon fotoğrafından (ön, sağ 45°, sol 45°) **kişinin kendisine benzeyen, dokulu 3D kafa** üreten; burnu mm/derece kaydırıcılarla düzenleyen; öncesi/sonrasını karşılaştıran web uygulaması.

| Kriter | Puan | Kazandıran |
|---|---|---|
| A. Benzerlik ve gerçekçilik | 40 | Kişi tanınıyor, **kendi burnu** (ortalama değil), gerçek ten dokusu, artefakt yok |
| B. Burun araçları | 30 | 6 temel araç çalışıyor, gerçek mm/derece, yumuşak, simetrik, anatomik (+6 ek araç) |
| C. Öncesi/sonrası | 20 | 6 standart görünüm, yan yana + perde, kamera araca göre döner |
| D. Sunum | 10 | Net gerekçe, lisanslar, dürüst sınırlar, akıcı demo |
| Bonus: hız | +5 / +10 / **+20** | Yüklemeden düzenlenebilir modele < 5 / 3 / **1 dk** |
| Bonus: video | +5 | Fotoğraflarla birlikte kısa video kullanılıyor |
| Bonus: ek kişi | +5 / kişi | Kişi 2 ve 3, 10 dk içinde, en az "kabul edilebilir" benzerlik |

**Kritik:** Gizli testteki **Kişi 1'in modeli 10 dakikada çıkmazsa takım puan alamaz.** Gri mesh veya 2D çıktı A kriterinden 0 alır. Jüri gözle puanlar, otomatik ölçüm yok.

---

## 2. Kesin kurallar (yarışma raporundan)

- Hazır açık modeller serbest; **model eğitimi beklenmiyor**. Sunumda şöyle söyleriz: *"önceden eğitilmiş modeller + kişi başına optimizasyon"*. "Model eğittik" veya "transfer öğrenme" demeyiz.
- **Ücretli/kapalı 3D üretim veya rekonstrüksiyon API'leri yasak.** Kodlama asistanları (Claude Code, Codex) serbest.
- Çekirdek akış yarışma süresinde yazılmalı. Başkasının kodu kendi işimiz gibi sunulmaz.
- Her modelin lisansı sunumda belirtilir; ticari olmayanlar README'de ayrıca işaretlenir.
- Proje kullanım hakkı Pro Sicht'e aittir. Gönüllü fotoğrafları ve 3D modelleri portföyde gösterilemez, internete yüklenmez, etkinlik sonunda silinir.
- Arayüz alt bilgisi ve README: **"Bu araç tıbbi karar yerine geçmez."** Gönüllüler yazılı onay verir.
- Donanım sunumda beyan edilir.

---

## 3. Mimari ve sözleşmeler

### 3.1 Akış

```
Frontend (React + three.js)                       Backend (FastAPI + PyTorch, RTX 5060 Ti)
┌──────────────────────────┐   fotoğraflar+video  ┌──────────────────────────────────────────┐
│ Yükleme + kontroller     │ ───────────────────► │ 1. Fotoğraf kontrolü (MediaPipe+OpenCV)  │
│ Editör (burun araçları   │                      │ 2. Landmark (478 nokta, 0° ve ±45°)      │
│   TARAYICIDA çalışır)    │                      │ 3. Çok açılı FLAME fit (şekil+kameralar) │
│ Karşılaştır + dışa aktar │ ◄─────────────────── │ 4. Burun iyileştirme (siluet kaybı) ★    │
└──────────────────────────┘  GLB + burun JSON    │ 5. Doku pişirme (foto → UV, harmanlama)  │
                               + elapsed_ms       │ 6. Dışa aktarma (GLB + burun ağırlıkları)│
                                                  └──────────────────────────────────────────┘
```
★ Burnu kişiye özgü yapan adım.

Fotoğraflar backend'e **bir kez** gider. Sonraki her kaydırıcı hareketi tarayıcıda vertex düzenlemesidir (sunucuya gidiş yok).

### 3.2 API (`contracts/api.md`) — ilk 30 dakikada sabitlenir

| Uç nokta | Girdi | Çıktı |
|---|---|---|
| `GET /health` | — | `{ "ok": true, "gpu": "RTX 5060 Ti", "cuda": true }` |
| `POST /check` | multipart: `front`, `right45`, `left45` (+ ops. `right90`, `left90`, `video`) | `{ "ok": bool, "issues": [ { "view": "front", "code": "NO_FACE|BLUR|POSE|DARK|SMALL_FACE", "message_tr": "..." } ] }` |
| `POST /reconstruct` | `/check` ile aynı | `{ "model_id": "...", "glb_url": "/outputs/<id>/head.glb", "nose_regions_url": "/outputs/<id>/nose_regions.json", "elapsed_ms": 42000, "steps_ms": { "check":..., "landmarks":..., "fit":..., "nose":..., "texture":..., "export":... }, "warnings": [] }` |
| `GET /outputs/<id>/...` | — | Statik dosyalar (GLB, JSON, debug PNG'ler) |

**Birim metre. Vertex sırası FLAME sırası (5023 vertex). GLB dokusu gömülü.**

### 3.3 `nose_regions.json` (backend → frontend)

```json
{
  "version": 1,
  "units": "meters",
  "vertex_count": 5023,
  "landmarks": { "pronasale": 0, "subnasale": 0, "nasion": 0, "alare_l": 0, "alare_r": 0 },
  "tools": [
    {
      "id": "dorsal_hump",
      "label_tr": "Burun sırtı kemeri",
      "unit": "mm",
      "min": -4, "max": 2, "default": 0,
      "view": "right90",
      "symmetric": false,
      "vertices": [/* FLAME vertex indeksleri */],
      "weights":  [/* 0..1 yumuşak geçiş ağırlıkları */],
      "direction": { "type": "axis", "axis": [0, 0, 1] }
    }
  ]
}
```
`direction.type`: `axis` (sabit eksen), `normal` (vertex normali), `radial_x` (orta hattan dışa/içe, simetrik genişlik araçları), `rotate` (uç kalkıklığı için subnasale etrafında döndürme, birim derece).

### 3.4 Değişiklik JSON'u (dışa aktarma, F12)

```json
{
  "model_id": "...",
  "exported_at": "2026-12-06T12:45:00+03:00",
  "tools": { "dorsal_hump": -2.0, "tip_projection": 1.5, "tip_rotation": 5.0 },
  "units": { "dorsal_hump": "mm", "tip_rotation": "deg" },
  "history": [ { "t": 0, "tool": "dorsal_hump", "value": -2.0 } ]
}
```

### 3.5 Koordinat kuralı
Y yukarı, Z öne (kameraya doğru), metre. glTF ile aynı. **İlk saatte FLAME'in eksenleri debug görüntüsüyle doğrulanır** (eksen ters dönmesi, UV'de v-flip, aynalama klasik hatalardır).

---

## 4. Repo yapısı

```
nose3d/
├── CLAUDE.md                 # ajan kuralları (AGENTS.md ile aynı)
├── AGENTS.md
├── README.md                 # teslimde jüri okur
├── .gitignore
├── contracts/
│   ├── api.md
│   ├── nose_regions.schema.json
│   └── changes.schema.json
├── backend/                  # Python 3.11, FastAPI, PyTorch cu128
│   ├── app/
│   │   ├── main.py           # FastAPI uç noktaları            (B)
│   │   ├── check.py          # fotoğraf kontrolleri            (D + B)
│   │   ├── landmarks.py      # MediaPipe                       (A)
│   │   ├── flame_model.py    # FLAME yükleme                   (A)
│   │   ├── fit.py            # çok açılı fit                   (A)
│   │   ├── nose_refine.py    # siluet kaybı                    (A)
│   │   ├── scale.py          # iris/göz mesafesiyle metrik ölçek (B)
│   │   ├── texture.py        # UV doku pişirme                 (B)
│   │   ├── export.py         # trimesh GLB + nose_regions.json (B)
│   │   ├── nose_regions.py   # burun bölgeleri tanımı          (C + A)
│   │   └── video.py          # videodan kare seçimi            (D)
│   ├── assets/               # FLAME, MediaPipe modeli — GIT'E GİRMEZ
│   ├── outputs/              # üretilen modeller — GIT'E GİRMEZ
│   ├── tests/
│   ├── requirements.txt
│   └── requirements-gpu.md
├── frontend/                 # Vite + React + TS + R3F + drei   (C, yükleme ekranı D)
│   ├── src/
│   │   ├── upload/           # yükleme + uyarılar (D)
│   │   ├── viewer/           # sahne, kamera ön ayarları (C)
│   │   ├── tools/            # burun araçları (C)
│   │   ├── compare/          # yan yana + perde (C)
│   │   └── export/           # GLB + JSON + PDF pafta (C)
│   └── public/sample/head.glb
├── scripts/
│   ├── run_test_set.py       # klasör → GLB + JSON + süre logu (B)
│   └── download_assets.md    # varlıkları elle indirme talimatı
├── data/                     # gönüllü fotoğrafları — GIT'E GİRMEZ, sadece desktop'ta
│   ├── dev/p01/...
│   └── holdout/p08/...
└── docs/
    ├── HACKATHON_PLAN.md     # bu dosya
    ├── README_draft.md
    ├── consent_form_tr.md    # gönüllü onay formu (D)
    └── slides/
```

---

## 5. Teknoloji ve kurulum

| Katman | Araç | Neden |
|---|---|---|
| Backend API | Python 3.11, FastAPI, uvicorn | Basit, async, dosya yükleme kolay |
| Hesaplama | PyTorch (**cu128**), Ömer'in RTX 5060 Ti'ı, AnyDesk ile | Saniyeler içinde fit; < 1 dk bonusu için |
| Fotoğraf kontrolü | MediaPipe Face Landmarker, OpenCV | Yüz var mı, bulanıklık, poz açısı; Apache 2.0 |
| Landmark | MediaPipe (görünüm başına 478 nokta) | 0° ve ±45° fit hedefleri |
| Kafa şablonu | **FLAME 2023 Open** (5023 vertex, metre, CC-BY-4.0) | Sabit topoloji: burun bölgeleri bir kez tanımlanır |
| Fit | Kendi PyTorch çok açılı optimizasyonumuz | Ortak şekil + görünüm başına poz/kamera |
| Burun | FLAME burun maskesinde vertex ofsetleri + siluet kaybı | Burun kişinin kendi burnu olur |
| Render/UV | nvdiffrast veya PyTorch3D (**yedek: NumPy**) | Görünürlük ve doku pişirme |
| Dışa aktarma | trimesh | Gömülü dokulu GLB, OBJ |
| Frontend | React + Vite + TypeScript | Hızlı kurulum |
| 3D görüntüleyici | three.js + React Three Fiber + drei | OrbitControls, GLTF yükleme, GLTFExporter |
| Burun araçları | Tarayıcıda BufferGeometry vertex düzenleme | Anında tepki |
| Ekstralar | jsPDF / canvas, FFmpeg | PDF pafta, video kareleri |

### Kurulum komutları

**Desktop (RTX 5060 Ti) — önce bu yapılır ve test edilir:**
```bash
# 1) NVIDIA sürücüsü (CUDA 12.8 desteği): nvidia.com
# 2) Python 3.11 (venv/conda) + Git
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); a=torch.randn(4096,4096,device='cuda'); print((a@a).sum().item())"
pip install fastapi "uvicorn[standard]" python-multipart mediapipe opencv-python numpy scipy trimesh pillow
```
- FLAME 2023 Open + maskeler + UV şablonu: https://flame.is.tue.mpg.de (ücretsiz hesap) → `backend/assets/flame/`
- MediaPipe modeli: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task → `backend/assets/mediapipe/`
- (İsteğe bağlı, **1 saat sınırı**) nvdiffrast veya PyTorch3D: cu128 için kaynaktan derleme. Olmazsa NumPy izdüşümü kalır.
- (İsteğe bağlı, **v0.1'den sonra**) MICA: https://github.com/Zielon/MICA — RTX 50'de derlenmeyebilir.
- Node 20+, ekran kaydı için OBS veya Windows Game Bar (ekranda saat görünmeli).

**Her laptop:** Git, VS Code + Claude Code (ve/veya Codex), Node 20+
```bash
cd frontend && npm i three @react-three/fiber @react-three/drei jspdf
```
**Bir laptop (CPU yedeği):** `pip install torch torchvision` + yukarıdaki backend paketleri. CPU ile de 10 dk sınırına sığılır (hız bonusu kaybolur ama sıfır puan riski kalkar).

**Herkes:** AnyDesk (oturumlar ~5 dk'da düşebilir).

### Çalışma düzeni (AnyDesk)
Kod laptopta yazılır → GitHub'a push → desktop'ta `git pull`. Backend ve frontend sunucuları desktop'ta **kendi terminallerinde** çalışır; AnyDesk düşse de hiçbir şey yeniden başlamaz.

---

## 6. Roller ve görev listeleri

A ve B en zor kısımda (fit) eşleşir; C ve D çevresini paralel kurar. Her liste zaman sırasındadır; bitince işaretlenir. **21:00 kapısı (v0.1) her şeyden önce gelir.**

| Rol | Kişi | Sahip olduğu | Birleştirir (merge) |
|---|---|---|---|
| A — Fitting (backend lideri) | ? | Landmark, çok açılı FLAME fit, burun siluet kaybı | Backend PR'ları |
| **B — Fitting + doku + hız** | **Yusuf** | Ölçek kalibrasyonu, doku pişirme, hız ayarı, test betiği | — |
| C — Görüntüleyici (frontend lideri) | ? | three.js görüntüleyici, burun araçları, karşılaştırma, dışa aktarma, responsive | Frontend PR'ları |
| D — Ürün + teslim | ? | Yükleme + fotoğraf kontrolleri, test fotoğrafları, video kareleri, README, slaytlar, provalar | — |

### A — Fitting
- [ ] 15:00 Repo oluştur, `CLAUDE.md` + `.claude/skills/` push, `main`'i koru
- [ ] 15:00 Ömer ile AnyDesk'te: cu128 PyTorch kur, GPU matmul testi
- [ ] 16:00 FLAME 2023 Open'ı PyTorch'ta yükle, ortalama kafayı render et, C için düz GLB çıkar
- [ ] 17:00 0° ve ±45°'de MediaPipe landmark'ları, MediaPipe→FLAME eşlemesi (embedding), debug overlay PNG'leri
- [ ] 18:30 Çok açılı fit: önce rijit poz, sonra şekil β + ortak odak uzaklığı
- [ ] 21:00 B ile v0.1: fit edilmiş kafa + ön doku görüntüleyiciye ulaşır
- [ ] 21:00–03:00 Burun iyileştirme: burun maskesinde vertex ofsetleri, ±45°/±90° siluet kaybı, pürüzsüzlük
- [ ] 07:00 Hiç ayarlanmamış bir kişide test; en kötü hatayı düzelt
- [ ] 09:00 Video karelerini ek görünüm olarak kullan (D ile); backend PR'larını sürekli birleştir

### B — Fitting + doku + hız (Yusuf)
- [ ] 15:00 FLAME varlıklarını indir (2023 Open, maskeler, UV şablonu), MediaPipe model dosyası, landmark embedding
- [ ] 16:00 FastAPI iskeleti: `/check`, `/reconstruct`, statik GLB sunumu, adım başına süre ölçümü
- [ ] 17:30 Doku v1: ön fotoğrafı UV haritasına izdüşür; trimesh ile gömülü dokulu GLB
- [ ] 21:00 A ile v0.1
- [ ] 21:00–03:00 Doku v2: 3 görünüm, görünürlük ağırlıkları, renk eşleme, dikiş yumuşatma, delik doldurma
- [ ] 21:00–03:00 İris/göz mesafesinden metrik ölçek (MICA hızlı kurulursa o)
- [ ] 03:00 nvdiffrast sadece 1 saatte derlenirse; yoksa NumPy izdüşümü kalır
- [ ] 10:00 Hız turu: modelleri önceden yükle (warm), daha az iterasyon, küçültülmüş girdiler → **< 1 dk**
- [ ] 10:00 `scripts/run_test_set.py`: klasör girer → GLB + JSON + süre logu çıkar

### C — Görüntüleyici, araçlar, karşılaştırma
- [ ] 15:00 Vite + React + TS + react-three-fiber uygulaması, düz FLAME GLB'yi yükle
- [ ] 16:00 OrbitControls, animasyonlu 6 kamera ön ayarı
- [ ] 17:00 Burun bölgeleri (vertex indeksleri + azalma) ve canlı mm/derece değerli 6 temel kaydırıcı
- [ ] 19:00 Tek kameralı yan yana karşılaştırma; geri al ve sıfırla
- [ ] 21:00 A/B ile v0.1: backend'den gelen gerçek model görüntüleyicide
- [ ] 21:00–03:00 Perde karşılaştırma, araç → kamera geçişi, GLB + JSON dışa aktarma
- [ ] 21:00–03:00 Birim testleri: +2 mm gerçekten 2 mm kaydırır, simetri, aralık uçları
- [ ] 07:00 Responsive düzen, ölçüm çizgileri, fark haritası, ek araçlar — bu sırayla
- [ ] Frontend PR'larını sürekli birleştir

### D — Yükleme, veri, teslim
- [ ] 15:00 Onay formu; 4 kişinin fotoğrafları (ön, ±45°, ±90°, 5–10 sn video) — sadece desktop'ta saklanır
- [ ] 15:30 Her takım üyesinin kumpas ölçümleri: kanat genişliği, burun uzunluğu (mm)
- [ ] 16:00 Yükleme ekranı: 3 etiketli alan + isteğe bağlı alanlar, poz çizimleri, ilerleme çubuğu, geçen süre
- [ ] 18:00 Fotoğraf kontrol uyarıları sade Türkçe, `/check`'e bağlı
- [ ] 21:00–03:00 Video kare ayıklama (OpenCV) + A için poz seçimi
- [ ] 21:00–03:00 README taslağı: kurulum, donanım, modeller + lisanslar, mimari
- [ ] 10:00 Tam provayı yönet: 3 kişi, saatli kayıt, her biri < 10 dk
- [ ] 10:00–11:30 Slaytlar (5–7): adım başına model, bizim eklediklerimiz, burnun kişiye özgü olduğunun kanıtı, kumpas MAE, süreler, lisanslar
- [ ] 12:30 Test sırasında ekran kaydını yürüt; 13:00'dan önce her şeyi yükle

---

## 7. B rolü — teknik notlar (Yusuf için)

### 7.1 FastAPI iskeleti
- Modeller (MediaPipe, FLAME) **uygulama açılışında bir kez** yüklenir (`lifespan`), istek başına değil → hız bonusu.
- Her adım `time.perf_counter()` ile ölçülür, `steps_ms` olarak döner; frontend toplam süreyi ekranda gösterir (F18).
- Çıktılar `backend/outputs/<model_id>/` altına: `head.glb`, `nose_regions.json`, `debug/*.png`.
- CORS: frontend portuna izin ver.

### 7.2 Doku v1 (17:30 hedefi)
1. Fit edilmiş FLAME mesh + ön kamera (A'dan gelir: R, t, odak uzaklığı).
2. Her UV texel'i için: üçgenin 3D noktasını hesapla → ön kameraya izdüşür → fotoğraftan renk örnekle (bilineer).
3. Görünürlük v1: vertex normali · kamera yönü > 0 olan yüzler. (Kesin görünürlük v2'de z-buffer ile.)
4. trimesh ile `TextureVisuals(uv=..., image=...)` → `export('head.glb')`. Frontend'de dokunun doğru oturduğunu kontrol et (UV v-flip!).

### 7.3 Doku v2 (gece)
- 3 görünüm: her texel için ağırlık = `max(0, n·v)^k` × görünürlük (z-buffer) × kenar azalması.
- Renk eşleme: ±45° görünümlerinin ortalama renk/parlaklığını ön görünüme eşitle (yüz maskesi içinde, LAB uzayında ortalama/std eşleme).
- Dikiş yumuşatma: ağırlıkları UV'de bulanıklaştır (feathering).
- Delik doldurma: hiçbir görünümün görmediği texel'ler (kafa arkası, kulak içi) → ten rengi ortalaması + UV'de inpainting (`cv2.inpaint`).
- **Kaş, göz, dudak kişinin kendi fotoğrafından gelmeli** (jüri bunu arar).

### 7.4 Metrik ölçek
- MediaPipe `refine_landmarks` / Face Landmarker iris noktaları → iris çapı ≈ **11,7 mm** (insanlarda oldukça sabit).
- Alternatif çapraz kontrol: göz bebekleri arası mesafe ≈ **63 mm** (yetişkin ortalaması).
- Ölçek faktörü FLAME mesh'ine uygulanır → kaydırıcıdaki 1 mm modelde gerçekten 1 mm olur. D'nin kumpas ölçümleriyle karşılaştırıp MAE'yi slayta koy (jüri sorusu 5).

### 7.5 Hız turu (< 1 dk)
- Warm modeller, GPU'da her şey, girdileri ~1024 px'e küçült, fit iterasyonlarını azalt (erken durdurma), doku çözünürlüğü 1024–2048.
- `steps_ms` ile en yavaş adımı bul, sadece onu optimize et.

### 7.6 `run_test_set.py`
```
python scripts/run_test_set.py --in data/holdout --out outputs/test_run --url http://localhost:8000
```
Her kişi klasörü için `/reconstruct` → GLB + JSON + `timing.csv` (kişi, toplam ms, adım ms'leri). 12:30 testinde Kişi 1, 2, 3 bununla hızla işlenir.

---

## 8. Burun araçları ve görünümler

### 8.1 6 temel araç (zorunlu)
| id | Araç | Ne değişir | Referans görünüm | Birim, aralık |
|---|---|---|---|---|
| `dorsal_hump` | Burun sırtı kemeri | Yandan görünen kemer azalır/artar | Profil | mm, −4 / +2 |
| `tip_projection` | Burun ucu çıkıklığı | Uç yüzden öne çıkar/geri gider | Profil, alt | mm, ±4 |
| `tip_rotation` | Burun ucu kalkıklığı | Uç yukarı/aşağı; burun-dudak açısı değişir | Profil | derece, ±15 |
| `tip_width` | Burun ucu genişliği | Yuvarlak/iri uç incelir/genişler | Ön, alt | mm, −3 / +1 |
| `alar_base_width` | Kanat tabanı genişliği | Kanatların yüze birleştiği genişlik | Ön, alt | mm, −4 / +2 |
| `dorsal_width` | Burun sırtı genişliği | Önden sırt çizgisinin genişliği | Ön | mm, ±2 |

### 8.2 6 ek araç (bonus)
| id | Araç | Referans görünüm | Birim, aralık |
|---|---|---|---|
| `radix` | Burun kökü (gözler arası başlangıç yüksekliği) | Profil | mm, ±3 |
| `nose_length` | Burun uzunluğu (kökten uca) | Profil | mm, ±5 |
| `columella` | Delikler arası köprü görünürlüğü | Profil, alt | mm, ±3 |
| `alar_flare` | Kanat açıklığı | Alt, ön | mm, ±2 |
| `deviation` | Eğrilik düzeltme (orta hatta getirme) | Ön | %, 0–100 |
| `supratip` | Uç üstü çukurluğu | Profil, çapraz | mm, ±2 |

### 8.3 Araç davranış kuralları
- Değişiklik bölge kenarına doğru **yumuşakça azalır**; basamak, yırtılma, delik yok.
- Kaydırıcıdaki değer modelde **gerçekten o kadar** mm/derece değişiklik yapar (ölçek tutarlı).
- Simetrik araçlar (genişlikler, kanat tabanı) sağ ve sol tarafı eşit etkiler; eğrilik düzeltme hariç.
- Aralık sonunda bile anatomik olarak makul bir burun kalır; doku ve renk bozulmaz.
- Araç seçilince kamera o aracın referans görünümüne döner (F7).

### 8.4 6 standart görünüm
Ön (0°) · Sağ çapraz (+45°) · Sağ profil (+90°) · Sol çapraz (−45°) · Sol profil (−90°) · Alt (alttan). Model yüz noktalarına göre baş dik ve düz karşıya bakacak şekilde hizalanır; 6 görünümün kamerası sabittir, öncesi ve sonrası aynı kamerayla çizilir.

---

## 9. Gereksinimler kontrol listesi

### Zorunlu (Must)
- [ ] F1 Üç zorunlu fotoğraf yükleme (ön, sağ çapraz, sol çapraz)
- [ ] F2 Eksik/uygunsuz fotoğrafta anlaşılır uyarı
- [ ] F3 Kişiye özgü 3D kafa; burun ortalama değil, kişinin burnu
- [ ] F4 Fotoğraflardan ten dokusu
- [ ] F5 Fare/dokunmayla döndürme ve yakınlaştırma
- [ ] F6 6 temel burun aracı, değer mm/derece olarak görünür
- [ ] F7 Araç seçilince kamera referans görünüme geçer
- [ ] F8 Öncesi/sonrası yan yana
- [ ] F9 Kaydırmalı (perde) karşılaştırma
- [ ] F10 6 standart görünüm tek tıkla
- [ ] F11 Sıfırla ve geri al
- [ ] F12 GLB veya OBJ+doku ve değişiklik JSON'u dışa aktarma

### İsteğe bağlı (Nice to have)
- [ ] F13 Video da kullanılarak model üretimi (+5)
- [ ] F14 6 ek burun aracı
- [ ] F15 Ölçüm çizgileri: alın–burun açısı, burun–dudak açısı, uç çıkıklığı, burun uzunluğu
- [ ] F16 Öncesi/sonrası mm farkının renkli haritası
- [ ] F17 6 görünümün öncesi/sonrası tek sayfa PNG/PDF pafta
- [ ] F18 Yüklemeden modele geçen sürenin ekranda gösterilmesi
- [ ] F19 Mobil uyumlu (responsive) arayüz

### Arayüz beklentileri
- Yükleme: 3 etiketli alan + örnek poz çizimi; isteğe bağlı profil/video alanı; teknik olmayan dilde uyarı ("Yüz bulunamadı", "Fotoğraf bulanık", "Başınızı biraz daha sağa çevirin"); ilerleme göstergesi + geçen süre.
- Editör: ortada dokulu model (sürükle-döndür, tekerlekle yakınlaştır); yanda araç paneli (etiketli kaydırıcı + anlık değer); görünüm düğmeleri, sıfırla, geri al.
- Karşılaştırma: aynı kamerayla yan yana; perde görünümü; ek olarak ölçüm çizgileri, fark haritası, pafta.
- Tasarım: sade, büyük net kontroller (hekim + hasta birlikte bakacak); öncesi/sonrası her zaman etiketli; boş/hata durumlarında anlamlı metin.

---

## 10. Zaman planı

| Saat | Aşama | Çıktı |
|---|---|---|
| 15:00–16:00 | Başlangıç: repo, CLAUDE.md, API sözleşmesi, RTX 5060 Ti'da cu128 PyTorch, MediaPipe, FLAME. D: onay, 4 kişinin fotoğrafları, kumpas | Sözleşme sabit |
| 16:00–21:00 | Kaba uçtan uca sürüm. A+B: landmark fit, ön doku, GLB · C: görüntüleyici, 6 görünüm, 6 kaydırıcı · D: yükleme + kontroller | **21:00 → `v0.1` etiketi** (sıfır puan riski kalkar) |
| 21:00–03:00 | Benzerlik. A: siluet kaybı, odak · B: çok açılı doku, dikişler, gerçek ölçek · C: perde, araç→kamera, geri al, dışa aktarma, mm testleri · D: video kareleri, README | **`v0.2`** |
| 03:00–09:00 | Hız ve kararlılık: < 1 dk, warm modeller, GPU · kumpas testi. Nöbetleşe uyku: **A ve C 03–07, B ve D 07–10** | **`v0.3`** |
| 09:00–11:30 | Bonuslar ve prova (sadece kararlı kodda): ek araçlar, fark haritası, PDF pafta, responsive. **10:00 tam prova:** 3 kişi, saatli kayıt, her biri < 10 dk | — |
| 11:30–12:30 | Dondurma: sadece hata düzeltme, son prova | **`v1.0`** |
| 12:30–13:00 | Gizli test: ekran kaydı, Kişi 1 → 2 → 3, yükleme | 13:00 yükleme kapanır |
| 13:30–16:00 | Sunumlar (takım başına en fazla 5 dk) | — |

**Kurallar:** Son etiketli sürüm asla bozulmaz. 45 dakikadan uzun takılan iş bırakılır veya sadeleştirilir. Kararsız kalınca önce burun ve doku (40 puan), sonra hız (+20).

---

## 11. Riskler ve önlemler

| Risk | Etki | Önlem |
|---|---|---|
| Burun ortalama çıkıyor | 40 benzerlik puanının çoğu gider | Landmark'ların üstüne ±45° ve ±90° siluet/profil kaybı |
| 12:30'da çalışan sürüm yok | Sıfır puan | 21:00'de kaba v0.1; her zaman etiketli çalışan sürüm |
| MediaPipe 90° profilde başarısız | Kötü fit | Landmark sadece 0° ve ±45°; ±90°'de sadece siluet |
| MediaPipe→FLAME eşlemesi kayık | Tüm fit kayar | İlk saatlerde embedding dosyasını debug overlay PNG'leriyle kontrol et |
| Bilinmeyen kamera ve ölçek | Kaydırıcıdaki mm gerçek mm değil; jüri sorar | Odak uzaklığı tahmini; ölçeği iris (~11,7 mm) / göz mesafesine (~63 mm) veya MICA'ya bağla |
| Doku dikişleri ve delikler | Gerçekçilik puanı düşer | Görünümler arası renk eşleme, dikiş yumuşatma, boşlukları ten rengiyle doldurma |
| nvdiffrast / PyTorch3D / MICA RTX 50'de (cu128) derlenmez | Saatler kaybolur | 1 saat sınırı, sonra düz NumPy izdüşümü |
| GPU desktop'a sadece AnyDesk ile erişim (5 dk oturumlar) | Hız bonusu kaybı | Sunucular kendi terminallerinde; git pull akışı; bir laptopta CPU yedeği |
| 3D hatalar (eksen dönmesi, UV v-flip, aynalama) | Sessizce yanlış çıktı | Her fotoğrafın üstüne landmark ve izdüşürülmüş mesh debug görüntüleri |
| 4 kişi, 4 ajan oturumu | Tutarsız kod, merge çakışmaları | Tek CLAUDE.md/AGENTS.md, repoda skill'ler, küçük PR'lar, her tarafa tek birleştirici |
| Yorgunluk | Son saatlerde hata | Nöbetleşe uyku: A/C 03–07, B/D 07–10 |

---

## 12. Lisanslar

| Bileşen | Lisans | Not |
|---|---|---|
| FLAME 2023 Open | CC-BY-4.0 | Ana şablon; serbest |
| FLAME doku verisi (istatistiksel) | CC BY-NC-SA | **Kullanmıyoruz**; doku kişinin fotoğraflarından |
| FLAME 2020 | Ticari olmayan araştırma | Kullanırsak README'de işaretle |
| MediaPipe | Apache 2.0 | Serbest |
| MICA | Ticari olmayan | İsteğe bağlı; kullanırsak README'de işaretle |
| VGGT kodu / `VGGT-1B` ağırlıkları | Kod ticari dostu / ağırlıklar CC-BY-NC-4.0 | İsteğe bağlı; ticari checkpoint başvuruyla |
| three.js, React, trimesh, FastAPI, OpenCV | MIT / BSD / Apache | Serbest |

**Kullanılmayanlar ve jüriye gerekçesi:** FaceLift ve LAM Gaussian kafa üretir, dokulu mesh vermez. TRELLIS, Hunyuan3D ve TripoSR ayrıntı uydurur (kişiye benzerlik düşük). Higgsfield ücretli ve kapalı (kurallara aykırı). Skullptor bilinen kamera parametreleri ister.

---

## 13. Ajan kuralları, .gitignore, Git akışı

### `CLAUDE.md` ve `AGENTS.md` (aynı içerik)
```markdown
# nose3d — ajan kuralları
Amaç: 3 fotoğraftan dokulu, kişiye benzeyen FLAME kafa + tarayıcıda burun araçları. Plan: docs/HACKATHON_PLAN.md
Sözleşmeler: contracts/ altındadır; formatı sadece takım kararıyla değiştir.
Klasör sahipliği: backend/app/{landmarks,flame_model,fit,nose_refine}.py = A; {main,scale,texture,export}.py + scripts/ = B; frontend/{viewer,tools,compare,export} = C; frontend/upload, backend/app/{check,video}.py, docs/ = D. Başkasının dosyasını değiştirmeden önce sor.
Birimler metre, Y yukarı, Z öne, FLAME vertex sırası (5023).
ASLA commit etme: backend/assets/, backend/outputs/, data/, *.pkl, *.npz, *.npy, *.pt, *.task, .env, yüz fotoğrafları.
Her değişiklikten sonra çalıştırarak doğrula; FLAME/MICA dosya yollarını tahmin etme, assets/ içine bak.
Küçük commit, kendi dalında çalış (a-fitting, b-texture, c-viewer, d-delivery), main'e PR ile.
Arayüz metinleri Türkçe; alt bilgi: "Bu araç tıbbi karar yerine geçmez."
"Model eğittik" deme: önceden eğitilmiş modeller + kişi başına optimizasyon.
```

### `.gitignore`
```
backend/assets/
backend/outputs/
data/
*.pkl
*.npz
*.npy
*.pt
*.pth
*.task
*.glb
!frontend/public/sample/*.glb
.env
__pycache__/
.venv/
node_modules/
dist/
*.mp4
*.jpg
*.jpeg
*.png
!docs/**/*.png
```

### Git akışı
- `main` korumalı, sadece PR. Backend PR'larını A, frontend PR'larını C birleştirir.
- Her 1–2 saatte bir PR; uzun yaşayan dal = gece birleştirme kabusu.
- Etiketler: `v0.1` (21:00), `v0.2` (03:00), `v0.3` (09:00), `v1.0` (12:30).
- Desktop'ta: `git pull` → sunucuyu yeniden başlat.

---

## 14. Test ve teslim prosedürü

### Gönüllü verisi
- 4 takım üyesi (geliştirme seti) + organizasyonun açılışta verdiği geliştirme seti.
- Mümkünse 2–3 ek gönüllü **saklı set** olarak ayrılır; sabah provasına kadar parametre ayarı için kullanılmaz.
- Çekim: telefon kamerası, iyi ve eşit ışık, nötr ifade, alın açık, gözlüksüz, yüz kadrajın büyük bölümünde. Ön, ±45°, ±90°, 5–10 sn video (baş sağdan sola yavaşça döner).
- Adlandırma: `data/dev/p01/front.jpg`, `right45.jpg`, `left45.jpg`, `right90.jpg`, `left90.jpg`, `video.mp4`.
- Kumpas: kanat genişliği, burun uzunluğu (mm) → kaydırıcı/ölçek doğrulaması (MAE slayta).
- Değerlendirme: her etiketli sürümde modelleri jüri ölçeğiyle (A1 genel benzerlik, A2 ten dokusu, A3 burun profili, A4 ön/alt burun, A5 bütünlük; 0–4) iki kişi puanlar.

### Gizli test (6 Aralık)
1. 12:30 gizli set (3 kişi) tüm takımlara verilir. **Ekran kaydı başlar, saat görünür.**
2. Kişi 1 → `/reconstruct` (≤ 10 dk, hedef < 1 dk). Sonra Kişi 2 ve 3.
3. Çıktıları kontrol et: GLB dokulu mu, burun araçları çalışıyor mu, JSON dışa aktarılıyor mu.
4. **13:00'dan önce** hackathon.prosicht.com'a takımın 6 karakterlik koduyla yükle (dosya başına en fazla 2 GB, takım başına 6 GB). Panel sunumdan önce kapanır.

### Teslim edilecekler
- [ ] Kaynak kod: GitHub repo linki (herkese açık veya jüriye erişim verilmiş)
- [ ] README.md: kurulum, gereken donanım, kullanılan modeller ve lisansları, kısa mimari
- [ ] Üretilen her dokulu test modeli (GLB veya OBJ + doku) + değişiklik JSON'u
- [ ] Test üretiminin ekran kaydı
- [ ] Canlı demo; ek olarak 2–3 dk demo kaydı (önerilir)
- [ ] 5–7 slaytlık sunum (PDF veya PPTX)

### Jürinin sorabileceği sorular (cevaplar hazır olsun)
1. Hangi modeli hangi adımda kullandınız?
2. Bu modeli neden seçtiniz? Başka hangi yolu denediniz?
3. Hazır modelin üzerine kendiniz ne eklediniz?
4. Burnun ortalama değil, kişinin kendi burnu olmasını nasıl sağladınız?
5. Kaydırıcıdaki mm değerinin modelde doğru uygulandığını nasıl kontrol ettiniz?
6. Çözümünüz nerede yetersiz kaldı? Daha fazla süreniz olsa neyi geliştirirdiniz?
7. En çok süre hangi adımda harcanıyor? Hangi donanımı kullandınız?
8. Kullandığınız modellerin lisansları neler? Yüz fotoğraflarını nasıl korudunuz?

---

## 15. Başlangıçta karar verilecekler
- [ ] cu128 PyTorch kuruldu ve RTX 5060 Ti'da GPU testi geçti mi?
- [ ] A, C, D rollerini kim alıyor? (B = Yusuf)
- [ ] Doku izdüşümü: nvdiffrast, PyTorch3D yoksa düz NumPy? (Öneri: NumPy ile başla)
- [ ] MICA hiç kullanılacak mı, yoksa ortalama FLAME + fit mi? (Öneri: 1. aşamada yok)
- [ ] 12:30 testinde ekranı kim kaydediyor, AnyDesk'te kim kalıyor?

---

## 16. Linkler

### Hesap açılacaklar
| Ne | Link | Not |
|---|---|---|
| FLAME | https://flame.is.tue.mpg.de | 2023 Open, 2020, maskeler, UV şablonu. MICA kurulumu da bu hesabı ister |
| Hugging Face | https://huggingface.co/join | Token: Settings → Access Tokens |
| GitHub | https://github.com/signup | Takım reposu |
| Yarışma yükleme paneli | https://hackathon.prosicht.com | Takım koduyla giriş |

### Kurulum kaynakları
- PyTorch cu128: https://download.pytorch.org/whl/cu128
- MediaPipe Face Landmarker (Python): https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python
- MediaPipe modeli: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- Node.js: https://nodejs.org · OBS: https://obsproject.com · AnyDesk: https://anydesk.com

### Yeniden kullanılacak repolar
| Repo | Link | Ne için | Dikkat |
|---|---|---|---|
| Multiview-3DMM-Fitting | https://github.com/YuelangX/Multiview-3DMM-Fitting | Sadece landmark ile çok açılı FLAME fit için temel | Kalibre kameralar için yazılmış; MediaPipe + bilinmeyen odak uzaklığına uyarla |
| FLAME_PyTorch | https://github.com/soubhiksanyal/FLAME_PyTorch | FLAME'i PyTorch'ta yükleme | Landmark embedding'i RingNet'ten |
| flame-fitting | https://github.com/Rubikplayer/flame-fitting | Resmi FLAME yükleme ve landmark fit | Eski Python/chumpy; sadece referans |
| photometric_optimization | https://github.com/HavenFeng/photometric_optimization | Render + UV kodu | İstatistiksel dokusunu kullanma; fotoğraftan pişir |
| metrical-tracker | https://github.com/Zielon/metrical-tracker | MediaPipe→FLAME ve kamera modeli referansı | Monoküler video izleyici; sadece kod ödünç al |
| SMIRK | https://github.com/georgeretsi/smirk | MediaPipe→FLAME landmark embedding dosyası için bakılacak yer | İlk saatte doğrula |
| VHAP | https://github.com/ShenhanQian/VHAP | `flame_editor.py` ile burun vertex'lerini görsel seçmek | CC-BY-NC-SA-4.0 |
| face-aesthetics-analysis | https://github.com/varghaei/face-aesthetics-analysis | Hazır burun oranı formülleri (ölçüm çizgileri) | — |
| MICA | https://github.com/Zielon/MICA | İsteğe bağlı metrik şekil başlangıcı | Ticari değil; RTX 50'de derlenmeyebilir; 1. aşamada yok |
| VGGT | https://github.com/facebookresearch/vggt | İsteğe bağlı: pozsuz fotoğraflardan kamera/derinlik | `VGGT-1B` ticari değil |
| nvdiffrast | https://github.com/NVlabs/nvdiffrast | Görünürlük, doku pişirme | 1 saat derleme sınırı |
| PyTorch3D | https://github.com/facebookresearch/pytorch3d | Alternatif render | 1 saat derleme sınırı |
| trimesh | https://github.com/mikedh/trimesh | GLB/OBJ dışa aktarma | — |
| React Three Fiber | https://github.com/pmndrs/react-three-fiber | Görüntüleyici | — |
| drei | https://github.com/pmndrs/drei | OrbitControls, GLTF yardımcıları | — |
| three.js | https://github.com/mrdoob/three.js | 3D motor, GLTFExporter | — |
| Skullptor | https://ubisoft-laforge.github.io/character/skullptor | Planlanmadı | Bilinen kamera parametreleri ister |

### Burun / yüz veri setleri (eğitim için değil; aralık, referans ve karşılaştırma için)
| Veri seti | Link | Ne işe yarar | Erişim |
|---|---|---|---|
| 3D Facial Norms (FaceBase) | https://facebase.org/facial_norms/ | Burun genişliği, çıkıklığı vb. için yaşa/cinsiyete göre normlar → kaydırıcı aralıkları, ölçüm çizgileri | Özet istatistikler açık; bireysel veri yetkiyle |
| Leeds burun modelleri | https://archive.researchdata.leeds.ac.uk/1084/ | 44 hizalanmış 3D burun mesh'i → deformasyonların makul kalıp kalmadığını kontrol | Açık, hemen indirilebilir |
| Headspace (LYHM) | https://www-users.york.ac.uk/~np7/research/Headspace | 3D kafa taramaları; FLAME kayıtları istenebilir | Başvuru; 38 GB |
| HDA Plastic Surgery DB | https://dasec.h-da.de/research/biometrics/hda-plastic-surgery-face-database/ | Gerçek burun ameliyatı öncesi/sonrası | E-posta başvurusu; ticari yasak |
| NoW Benchmark | https://now.is.tue.mpg.de | Metrik 3D yüz hatası referansı | Kayıt |
| FaceScape | https://facescape.nju.edu.cn | Çok açılı 3D yüz verisi | Lisans formu + e-posta |

---

*Son güncelleme: 5 Aralık 2026, 15:10. Plan değişirse önce bu dosya güncellenir, sonra kod.*
