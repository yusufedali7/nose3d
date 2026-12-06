# A (fitting) — devir notu

Durum tarihi: 5 Ara 2026, akşam. `main` = `a-fitting` = e06aed7 (PR #16). Backend testleri: 99 geçti, 1 atlandı.

## Mevcut durum

- Fit: FLAME 2023 Open, çok açılı landmark fit'i (rijit → şekil 100 bileşen). Ön ayar `ava256`, bir fit ~1.6 s.
- Burun: `nose_refine`, `alar_flare` +1 mm sabit kanat önceli uygular. Fotoğraftan burun iyileştirme yok (denenenler aşağıda).
- Video bonusu: `video_frames.py` en fazla 6 kare seçer. Kareler fit'e girer, doku yalnızca fotoğraflardan gelir.
- `/reconstruct` p01–p05'te 3.4–3.9 s (kapı < 10 s).
- Video işi için B'nin dosyaları `main.py` ve `texture.py` değişti (ek bir opsiyonel `view_weights` argümanı). Bu değişiklik görev gereğiydi; B bilgilendirilmeli.

## Bayraklar (ortam değişkeni) ve varsayılanlar

| Bayrak | Varsayılan | Neden |
|---|---|---|
| `NOSE3D_FIT_PRESET` | `ava256` | `ava256`: λ_β 1e-5, 100 bileşen, burun ×8, göz/ağız ×1. `legacy`: 1e-4, 300 bileşen, ×3, ×2. 16 Ava256 deneğinde 5 katlı CV ile seçildi: burun hatası 4.91 → 3.85 mm, > 0.3 mm kötüleşen 2/16. |
| `NOSE3D_ALAR_FLARE_MM` | `1.0` | Fit kanatları dar çıkarıyor. Sabit kaydırma kitleye bağlı (Ava256 denekleri hedef kullanıcılarımızdan farklı), bu yüzden CV'de hâlâ yardım eden en küçük değer seçildi: kanat hatası \|5.4\| → \|4.5\| mm, kötüleşen 1/16. |
| `NOSE3D_LMK_CORRECTION` | paketteki `app/lmk_correction.json` (`off` → kapalı) | MediaPipe noktası ile FLAME embedding noktası arasındaki sistematik kayma, Ava256'nın 36 deneğinden; yalnızca denekler arasında tutarlı 40 landmark (τ=1, α=1). 6 katlı CV: burun 3.81 → 3.45 mm, yüz 3.62 → 3.36 mm; kötüleşen 3/36 (> 0.1 mm 1, > 0.3 mm 0). p01–p06, p08 renderlarında (`debug/lmk_on_off/`) kimse belirgin kötü değil; px hatası her görünümde 0.3–1.7 px artar (beklenen: model noktaları MediaPipe'tan bilerek uzaklaşır). |
| `NOSE3D_DENSE` | `1` (açık; `0` → kapalı) | RealDenseFace yoğun fit'i (B'nin `dense_fit.py`): MediaPipe fit'inden sonra şekli ağın 5023 nokta tahminine yeniden fit eder; şüpheliyse temel fit kalır. RealDenseFace'in 13 doğrulama deneğinde (ağ görmedi; tam işlem hattı, `benchmark_nose.py --variants pipeline pipeline_dense`): burun 3.44 → 2.30 mm, yüz 3.21 → 2.73 mm; > 0.3 mm kötüleşen 0/13, iyileşen 10/13, yedeğe düşen 0/13. London 20 kişide burun yayılımı / GT: uzunluk 0.57 → 0.66, kanat 0.48 → 0.51, uç çıkıklığı 0.39 → 0.59 (kemer 0.20 → 0.18). Render'lar doğal: `debug/dense_on_off/`, `debug/london_dense/noses_profile.jpg`. Kişi başına süre ~5.5 → ~9 s. Ağırlıklar `backend/assets/rdf/` (timm: `pip install --no-deps timm safetensors`). Lisans: kod+ağırlık MIT, Ava256 (CC BY-NC) ile eğitilmiş, DINOv3 omurgası → ticari olmayan. |
| `NOSE3D_VIDEO_FIT_WEIGHT` | `0.25` | Bonus için. p05'te ön ve ±45 fotoğraf px hatası 0.06–0.21 düştü, left90 +0.13 px arttı, şekil farkı ≤ 1.3 mm. Daha yüksek ağırlıkta left90 daha çok bozuluyor (1.0'da +0.42). |
| `NOSE3D_VIDEO_TEXTURE_WEIGHT` | `0` | p05 videosu 352×624 ve sıkıştırılmış. Dokuya katılınca ±45 ve yan görünümde dikiş, çift ağız köşesi ve bulanıklık oluştu. |

Ava256 lisansı CC BY-NC 4.0. Veri depoda yok (`data/benchmark/`, gitignore'da).

Landmark correction: 40 averaged landmark offsets derived from Ava256 (CC BY-NC 4.0) — non-commercial; can be switched off with NOSE3D_LMK_CORRECTION=off. CV result: nose 3.81 → 3.45 mm, face 3.62 → 3.36 mm (36 subjects).

## Benchmark sonuçları (Ava256, 16 denek; 6 doğrulama + 10 eğitim bölümü)

Ortalamalar (mm, tam işlem hattı):

| Ayar | Burun | Yüz | \|Kanat\| | \|Uzunluk\| | \|Çıkıklık\| |
|---|---|---|---|---|---|
| legacy + flare 2 | 4.91 | 3.79 | 3.64 | 3.33 | 2.60 |
| ava256 + flare 1 (şimdiki) | 3.82 | 3.64 | 4.56 | 2.39 | 1.81 |

Kanat genişliği hatası 16 denekten 11'inde > 0.3 mm kötüleşti (bilinen ödünleşim). Flare 2 ile kanat hatası \|3.7\| mm olurdu.

Ortalamaya çekme (shrinkage), ham fit, flare yok. Model: hata = a + b·(GT − FLAME ortalaması):

| Ölçü | legacy r / b | ava256 r / b |
|---|---|---|
| Kanat genişliği | −0.93 / −0.66 | −0.90 / −0.56 |
| Uzunluk | −0.74 / −0.66 | −0.68 / −0.54 |
| Uç çıkıklığı | −0.93 / −1.04 | −0.91 / −1.04 |

FLAME ortalaması: kanat 35.2, uzunluk 42.3, çıkıklık 15.1 mm. Uç çıkıklığı hiç geri kazanılmıyor (eğim ≈ −1).

Bizim kişiler, ava256 ile (legacy'ye göre): her görünümde px hatası 0.1–1.0 daha düşük. Burun 0.5–1.7 mm daha kısa, uç 0.7–1.5 mm daha az çıkık. p01 ve p03'te yan fotoğrafa göre uç her iki ayarda da yetersiz.

## Denenip bırakılan burun yöntemleri

| Yöntem | Sonuç |
|---|---|
| Üçgenleme ile burun iyileştirme (±45 MediaPipe noktaları) | Sentetik veride daha kötü; Ava256'da 4.29 → 6.09 mm. Bırakıldı. |
| Yerleşim kaydırma (burnu öne/yukarı taşıma) | Kapıyı geçmedi. |
| Fotoğraftan kanat oranı (ön fotoğraf kenarı / iç göz köşesi) | Hedefler +2…+13 mm arası; ZUE409'da ters yön. Güvenilmez. |
| `alar_base_width` aracı | alare noktalarını oynatmıyor, kanat hatası değişmiyor. |
| Sabit `alar_flare` +2 | Gönderildi, sonra fit düzeltmesiyle +1'e indirildi. |
| Sabit sapma düzeltme alanı | Kitle farkı nedeniyle yapılmadı (karar). |
| De-shrinkage (burun farkı × k, `NOSE3D_NOSE_DESHRINK`) | 6 Ara: kapıyı geçmedi (k 1.3: 7/36 denek > 0.3 mm kötü, en kötü +1.39 mm; CV −0.06 mm). Uç çıkıklığı ve kemerde fit–GT korelasyonu 0.32 / 0.07: büyütülen şey gürültü. Kapalı (k = 1). `tools/experiments/deshrink/`. |

## Açık işler

0. Yoğun fit açıkken `alar_flare` +1 mm artık kanatları fazla genişletiyor olabilir: 13 doğrulama deneğinde yoğun fit'in kanat hatası flare olmadan ortalama −0.3 mm, +1 mm ile +0.7 mm (burun ortalamasına etkisi < 0.01 mm). Yoğun fit açıkken flare'i 0'a çekmek ayrı bir kapıyla ölçülmeli. Ağırlıklar yoksa (yedek CPU dizüstü) her istekte "yoğun fit kullanılmadı" uyarısı görünür; B ile konuş (uyarı yalnızca ağırlık varken başarısızlıkta gösterilebilir).
1. Kumpas kontrolü: D'nin p01–p04 ölçümleri (kanat genişliği, burun uzunluğu, mm) bekleniyor; şablon `docs/calipers_template.csv`. Ölçümler gelince `backend/tools/experiments/ab/ab_preset.py` çıktısıyla karşılaştır.
2. Uç çıkıklığı: hiçbir ayar geri kazanmıyor. Yan/±45 fotoğraftan bir profil siluet terimi düşünülebilir. Kapı: Ava256'da burun ortalaması iyileşmeli, > 0.3 mm kötüleşen ≤ 3/16 olmalı, p01–p04 renderları doğal görünmeli.
3. PR #10 incelemesi: bu oturumda yapılmadı; içeriğini GitHub'da kontrol et.
4. p05 fotoğrafları standart adlara elle çevrilmeli (`data/` izin kuralı aracın yeniden adlandırmasına izin vermiyor). Eşleme (MediaPipe yaw'ına göre): WhatsApp… → `front.jpg`, `3.jpeg` → `right45.jpg`, `1.jpeg` → `left45.jpg`, `2.jpeg` → `left90.jpg`, `4.jpeg` → `right90.jpg` (yüz bulunamıyor). Video `video.mp4.mp4`; deney betikleri iki adı da kabul eder. `experiments/video` betikleri standart adları bekler.
5. `contracts/api.md` güncellendi: `video` alanının davranışı ve `steps_ms["video"]`. Frontend (C) bilgilendirilmeli.

## Nasıl çalıştırılır

Venv `C:/nose3d/venv`. Komutlar `backend/` içinden:

```bash
# Ava256 benchmark (veri data/benchmark/ava256 altında hazırsa prepare gerekmez)
../venv/Scripts/python tools/benchmark_nose.py prepare --n 6                              # doğrulama bölümü
../venv/Scripts/python tools/benchmark_nose.py prepare --split train --subjects <ID...>   # ek denekler
../venv/Scripts/python tools/benchmark_nose.py run --variants baseline pipeline            # → debug/benchmark_nose/report.json
NOSE3D_FIT_PRESET=legacy NOSE3D_ALAR_FLARE_MM=2 ../venv/Scripts/python tools/benchmark_nose.py run --variants baseline pipeline

# Kuru çalıştırma (dry run): önce sunucu, sonra test seti
../venv/Scripts/python -m uvicorn app.main:app --port 8000
../venv/Scripts/python ../scripts/run_test_set.py --in ../data/dev --out outputs/test_run --url http://127.0.0.1:8000   # GLB + timing.csv
../venv/Scripts/python tools/robustness.py ../data/dev --out ../debug/robustness   # görünüm başına yaw/px + render, kapı < 10 s
../venv/Scripts/python -m pytest -q
```

Organizatörlerin seti gelince yol `data/devset/` olacak.

## Deney betikleri ve debug dosyaları

Betikler `backend/tools/experiments/` altında. Her betiğin işi ve sonucu klasörün `README.md` dosyasında.

| Klasör | İçerik |
|---|---|
| `tuning/` | Hiperparametre ızgarası (`tune.py`; sonuçlar `debug/experiments/tune_results.json`), 5 katlı CV (`cv.py`), shrinkage ve denek tabloları (`final_tables.py`), p01–p04 burun renderları |
| `ab/ab_preset.py` | p01–p04 legacy vs ava256: px hatası, mm ölçüler, render sayfaları |
| `video/` | p05 fotoğraf vs fotoğraf+video (`ab_video.py`), fit ağırlığı taraması (`sweep.py`), 1080p süre testi (`budget.py`) |
| `lmk_corr/` | Landmark düzeltmesi: Ava256 ofsetleri + yayılım + 6 katlı CV (`lmk_corr.py`), bizim kişilerde etki (`our_people.py`); sonuç `README.md` |
| `nose_tri/`, `profile90/`, `edges45/`, `width/` | Başarısız burun yöntemleri ve kanat genişliği denemeleri |

Debug çıktıları (`debug/`, gitignore'da; yüz içerir):
- `benchmark_nose/`
- `experiments/`
- `fit_tune/`
- `ab_preset/`
- `video/`
- `robustness/`
- `width/`
- `nose_tri/`
