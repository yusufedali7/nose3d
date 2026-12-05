# nose3d — Codex devir dosyası (17:21, 5 Aralık 2026)

Bu dosya, projeyi sıfırdan bilmeyen bir ajanın (Codex) kaldığımız yerden devam edebilmesi için yazıldı. Repo: https://github.com/yusufedali7/nose3d (private). Kullanıcı: Yusuf Edalı (rol B), Türkçe konuşur. Yanıtlar Türkçe, kısa, uygulanabilir olsun.

## 1. Proje ve yarışma
- **Etkinlik:** Marmara Bölgesi Yapay Zekâ Hackathonu, Sakarya Üniversitesi, 5–6 Aralık 2026 (Pro Sicht ile). Konu: "Fotoğraftan 3D Burun Simülasyonu".
- **Ürün:** 3 telefon fotoğrafı (ön, sağ 45°, sol 45°; opsiyonel ±90° ve 5–10 sn video) → kişiye benzeyen, dokulu FLAME kafa → 6 temel burun aracı (mm/derece, +6 ek) → öncesi/sonrası karşılaştırma (6 standart görünüm, yan yana + perde, kamera araca göre döner).
- **Takvim:** Kod dondurma 6 Aralık **12:30**. Gizli test 12:30–13:00: 1. kişi 10 dk içinde model üretmezse **takım 0 alır**; 2. ve 3. kişi +5'er. Yükleme hackathon.prosicht.com, 13:00'e kadar. Sunum 13:30, 5 dk.
- **Puan:** A benzerlik 40, B araçlar 30, C karşılaştırma 20, D sunum 10. Bonus: hız (<5/3/1 dk = +5/+10/+20), video +5, ek kişi +5. Gri mesh veya 2D çıktı A'dan 0 alır. Jüri modeli gerçek yüzle aynı açılardan yan yana **gözle** karşılaştırır.
- **Kurallar:** Hazır açık modeller serbest; ücretli/kapalı 3D API yasak; çekirdek akış etkinlikte yazılmalı. Pro Sicht proje kullanım hakkına sahip, ticari olmayan modeller beyan edilmeli. Gönüllü fotoğrafları/3D modelleri internete yüklenmez, etkinlik sonunda silinir. Alt bilgi: "Bu araç tıbbi karar yerine geçmez." "Model eğittik" denmez: **önceden eğitilmiş modeller + kişi başına optimizasyon**; transfer learning kullanılmıyor.

## 2. Mimari (karar verildi, değiştirme)
- **Geri uç:** Python 3.11, FastAPI, uvicorn. PyTorch cu128 (RTX 5060 Ti = Blackwell; eski CUDA kurma). GPU makinesi Ömer'in masaüstü (AnyDesk, oturum ~5 dk'da düşer; sunucular kendi terminallerinde; laptop → push → masaüstünde `git pull`). Bir laptopta CPU yedeği.
- **İşlem hattı:** check → MediaPipe landmark (0° ve ±45°; ±90°'de sadece silüet) → FLAME 2023 Open çoklu görünüm fit (önce rijit poz, sonra şekil β + ortak odak uzaklığı) → burun inceltme (burun maskesinde vertex ofsetleri + silüet kaybı) → metrik ölçek (iris ≈ 11,7 mm / göz bebekleri arası ≈ 63 mm) → UV doku pişirme (NumPy) → trimesh GLB/OBJ + `nose_regions.json`.
- **Ön yüz:** React + Vite + TS + three.js (react-three-fiber + drei). Burun düzenleme tarayıcıda BufferGeometry vertex düzenlemesi; sunucuya gitmez.
- **Birimler/eksenler:** metre; Y yukarı, Z öne (kameraya doğru), +X = kişinin solu; FLAME vertex sırası (5023) asla değişmez. **Kamera kuralı = `fit.Camera` (OpenCV):** `X_cv = R·X + t`, `u = W/2 + f·x/z`, `v = H/2 + f·y/z`. `texture.py` içindeki eski glTF/OpenGL açıklaması bununla çelişirse docstring'i güncelle.
- **Kullanılmaz:** Gaussian-splat kafalar (FaceLift, LAM), genel image-to-3D (TRELLIS, Hunyuan3D, TripoSR), ücretli/kapalı API'ler, FLAME'in istatistiksel albedo dokusu. MICA/VGGT ticari değil: faz 1'de kullanılmıyor. nvdiffrast/PyTorch3D yalnızca 1 saat sınırıyla; olmazsa NumPy kalır.
- **API:** `GET /health`, `POST /check`, `POST /reconstruct` (alanlar: front, right45, left45, right90, left90, video). Yanıt: `model_id, glb_url, nose_regions_url, elapsed_ms, steps_ms {check,landmarks,fit,nose,texture,export}, warnings`. Sözleşmeler: `contracts/api.md`, `nose_regions.schema.json`, `changes.schema.json`. Araç kimlikleri: dorsal_hump, tip_projection, tip_rotation, tip_width, alar_base_width, dorsal_width (temel); radix, nose_length, columella, alar_flare, deviation, supratip (ek).
- **GLB notu (C için):** GLB'de dikiş vertex'leri çoğaltılır; ilk 5023 vertex FLAME sırası, kopyalar sona eklenir.

## 3. Roller ve dosya sahipliği
- **A (Ömer):** `backend/app/{landmarks,flame_model,fit,nose_refine}.py`, backend PR'larını birleştirir. GPU masaüstü.
- **B (Yusuf):** `{main,scale,texture,export}.py`, `scripts/`. Doku, ölçek, hız, `run_test_set.py`.
- **C:** `frontend/{viewer,tools,compare,export}`; frontend PR'larını birleştirir. `nose_regions.py` = C + A.
- **D:** `frontend/upload`, `backend/app/{check,video}.py`, `docs/`, test fotoğrafları, kumpas ölçümleri, sunum.
- Başkasının dosyasını değiştirmeden önce sor. Her rol kendi dalında çalışır (a-fitting, b-texture, c-viewer, d-delivery), `main`'e PR ile; `main` korumalı, doğrudan push yok.
- **Codex'in rolü:** Bağımsız denetçi. `eval/` ve `docs/` dışında kod yazmaz, ölçer ve raporlar. Ayrı worktree/dal: `git worktree add ../nose3d-codex -b codex/eval origin/main`.

## 4. Repo durumu (17:21)
- `main`: `2e9b503 docs: claude skills ve birleşik CLAUDE.md/AGENTS.md (#1)` ← `60dfc30 Merge PR #3 (a-fitting)` ← PR #2 (b-texture) da birleşti. Etiket: yalnızca `v0.0`. `v0.1` yok.
- **Skill'ler** `.claude/skills/` altında: face-reconstruction, nose-tools, viewer-compare, hackathon-delivery. Codex bunları otomatik okumaz, işe başlamadan ilgili `SKILL.md`'yi oku.
- **Testler (`backend/`, pytest):** 25 geçti, 1 kaldı, 15 hata. Hepsi eksik varlıktan, kod hatası değil.
- **A tarafı:** landmarks, flame_model, fit, nose_refine yazılmış (NotImplementedError yok). `backend/tools/eval_heldout.py` var, `eval/` ile örtüşmesine dikkat et.
- **B tarafı (yapıldı):** scale v1 (iris/IPD, makul aralık 52–75 mm dışı → 63 mm), texture v1 (ön görünüm, n·v^k ağırlığı, delik doldurma, 1024²), export (GLB, OBJ+MTL+PNG, şema doğrulaması), main orkestrasyonu (STUB yedekleri, `steps_ms`), run_test_set.py (varsayılan URL 127.0.0.1).
- **C tarafı:** `c-viewer` dalında hiç commit yoktu (17:10). Güncel durumu kontrol et; v0.1 için viewer şart.
- **D tarafı:** onam formu, çekim protokolü (`docs/capture_protocol.md`), kumpas şablonu (`docs/calipers_template.csv`) var.

## 5. En acil engel: eksik varlıklar
`backend/assets/` içinde VAR: `flame/flame2023_Open.pkl`, `flame/FLAME_masks.pkl`, `flame/FLAME_texture.npz`, `mediapipe/face_landmarker.task`.
**YOK:** `mediapipe_landmark_embedding.npz` (15 test buna bağlı) ve `flame_uv.npz` (1 test).
- `flame_uv.npz`: `texture.py` yoksa `FLAME_texture.npz` içinden `vt`/`ft` okuyor. Bunu `flame_uv.npz` olarak üreten küçük bir betik yazılabilir; **önce `FLAME_texture.npz` anahtarlarını (`np.load(...).files`) oku, tahmin etme.**
- `mediapipe_landmark_embedding.npz`: MediaPipe 478 noktasının FLAME yüzeyindeki barisentrik karşılığı. Kaynağı A'ya sor; metrical-tracker / MICA ailesi ya da SMIRK reposunda olabilir (**doğrulanmadı**). Bulunca `backend/assets/` altına koy, commit etme (`.gitignore` *.npz).
- Dosya yollarını tahmin etme; `assets/` içine bak.

## 6. Yapılacaklar (öncelik sırasıyla)
1. Eksik iki varlığı sağla → `pytest -q` tüm testler geçsin.
2. 21:00 hedefi **v0.1**: gerçek fotoğraflarla uçtan uca (landmark → fit → ön doku → GLB) viewer'a ulaşsın; `main`'e birleştir, `git tag v0.1`. Fit sonucunun fotoğraf üstündeki debug görselini (izdüşen mesh) üret: eksen/ayna hataları sessizdir.
3. 21:00–03:00: **Texture v2** (3 görünüm, z-buffer/NumPy görünürlük, LAB renk eşleme, dikiş yumuşatma, boşluk doldurma, göz küresi), ölçeği gerçek veriyle doğrula.
4. 03:00: nvdiffrast yalnızca 1 saatte derleniyorsa; yoksa NumPy kalır.
5. 10:00: Hız turu (modelleri sıcak tut, iterasyon azalt, girdi küçült) → hedef <1 dk; `run_test_set.py` ile 3 kişilik prova, ekran kaydı (saat görünür).
6. 11:30–12:30: yalnızca hata düzeltme; 12:30'da `v1.0`.
- Uyku vardiyası: A/C 03–07, B/D 07–10. 45 dk'dan uzun süren engeli bırak/basitleştir. Son etiketli sürümü bozma.

## 7. Denetim (Codex'in asıl işi) — `docs/EVAL_PITCH_PLAN.md`
`EVAL_PITCH_PLAN.md` dosyası `eval/` yapısını, kapı kriterlerini ve prompt'ları içerir. Özet:
- **Aday kapıları:** cu128'de ≤60 dk kurulum, ticari lisans, ek süre ≤10 sn, taban çizgisine göre fayda, API sözleşmesini bozmama.
- **Adaylar:** MediaPipe (taban çizgisi), SMIRK (hızlı başlangıç şekli; lisansı doğrula), Pixel3DMM (pytorch3d/nvdiffrast + MICA bağımlılığı, cu128 riski; etkinlik sonrası), KaoLRM (denenmedi), MICA ve FaceLift (ticari değil, kullanma).
- **Metrikler:** yeniden izdüşüm hatası, kumpas MAE (kanat genişliği, burun uzunluğu), kaydırıcı mm doğruluğu + simetri, tekrarlanabilirlik, süre (p50/p95), profil örtüşmesi, öneri tutarlılığı.
- **Açıklanabilir öneri motoru (v0.2+, v0.1'i riske atma):** `backend/app/suggest.py` + `contracts/suggestions.schema.json`. Oranlar: kanat/yüz genişliği (referans ≈0,20), kanat/kantal arası, burun uzunluğu/yüz yüksekliği, uç orta hat sapması; sapma mm'ye çevrilir ve kaydırıcı önerisi gerekçesiyle verilir. "Referans aralığa göre" dil kullan, "ideal burun" deme. Karar hekimde. MediaPipe indekslerini tahmin etme, resmi canonical mesh kaynağına bak.

## 8. Pazarlama ve sunum
- **Tek cümle:** "Klinik donanımı olmadan, telefon fotoğrafından, her kaydırıcısı gerçek milimetre olan ve her önerisi açıklanabilen 3D burun simülasyonu."
- **Çerçeve:** Yapay zeka şekli çıkarır ve ölçer; düzenleme deterministik ve ölçülebilir (oyun karakter yaratma ekranı gibi, üretken filtre değil). Ticari sistemler (Vectra, Crisalix) kapalı/ücretli; biz açık modeller, yerel çalışma (fotoğraf dışarı çıkmaz), lisans şeffaflığı.
- **Sunumda yalnızca ÖLÇÜLMÜŞ sayı** (kumpas MAE, süre, test sayısı). Ölçülmemiş doğruluk iddiası yok. KVKK "uyumlu" iddiası yok (hukuk görüşü gerekir).
- **Dürüst sınırlar:** ölçek varsayımı (göz bebeği ≈ 63 mm), hata durumları, tıbbi karar yerine geçmez.
- **Organizatör sunumu (deck.prosicht.com):** 7 slayt; jüri gözle karşılaştırır; 2D/dokusuz mesh kabul edilmez; 6 temel + 6 ek araç; hız bonusu eşikleri. Yapay zeka kullanımı için ayrı puan kriteri yok (mentor "bakılabilir" dedi, doğrulanmadı).
- **Hekim görüşmesi:** Fotoğraftan simülasyon kullanan hekimler (kamuya açık kaynaklarda): Prof. Dr. Furkan Erol Karabekmez (Crisalix 3 fotoğraf → 3D), Dr. Berke Özücer (Crisalix), Op. Dr. Ali Çetinkaya (klinik içi yapay zeka asistanı), Prof. Dr. Selçuk İnanlı (Estetik Simülatörü), Medipol Aesthetic. Telefon numaraları doğrulanmadı; resmi sitelerden alınmalı.

## 9. Güvenlik ve çalışma kuralları
- ASLA commit etme: `backend/assets/`, `backend/outputs/`, `data/`, `*.pkl`, `*.npz`, `*.npy`, `*.pt`, `*.task`, `.env`, yüz fotoğrafları, gönüllülerin üretilmiş kafaları, FLAME dosyaları.
- Her değişiklikten sonra çalıştırarak doğrula; kanıt = komut + çıktı. Emin değilsen "doğrulanmadı" de. Uydurma sayı yazma.
- Ağır bağımlılık (pytorch3d, nvdiffrast, MICA) kurmadan önce kullanıcıya sor.
- Küçük commit; PR aç, birleştirmeyi ilgili sahip yapar. `--admin` ile korumayı atlama.
- Kullanıcı yoğun ve yorgun olabilir: kısa raporla, bir sonraki somut adımı yaz.

## 10. Referans dosyalar
- `docs/HACKATHON_PLAN.md` (ana plan, 16 bölüm; §0.1 repo kurulum prompt'u, §3 sözleşmeler, §6 rol listeleri, §8 araçlar, §9 F1–F19, §11 riskler, §14 test/teslim, §16 bağlantılar)
- `docs/EVAL_PITCH_PLAN.md` (denetim + pazarlama + prompt'lar)
- `CLAUDE.md` ve `AGENTS.md` (aynı kurallar), `.claude/skills/*/SKILL.md`
- Ömer'in brief'i ve organizatör raporu (PDF) kullanıcıdadır.
