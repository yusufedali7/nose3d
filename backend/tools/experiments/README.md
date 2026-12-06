# backend/tools/experiments/

Sahibi: A. Burun doğruluğu, fit ayarı ve video denemelerinde kullanılan betikler, kayıt amaçlı.

- **Durum:**
  - **kullanıldı**: sonucu `main`'de varsayılan oldu.
  - **başarısız**: kapıyı geçmedi, ürüne girmedi.
  - **araç**: ölçüm veya render yardımcısı.
- **Çıktılar:** `debug/` altına yazılır. `.gitignore` burada yalnızca `.py` ve `README.md` dosyalarını izler.
- **Veri:** depoda yok.
  - `data/benchmark/ava256`: CC BY-NC 4.0, yalnızca değerlendirme.
  - `data/dev/p01–p05`: gönüllüler.
  - `data/synth/n01–n05`: `tools/render_synthetic.py` ile üretilir.
- **Çalıştırma:** `backend/` içinden `../venv/Scripts/python tools/experiments/<klasör>/<betik>.py`.
- **Bayat betikler:** `profile90/` ve `edges45/` eski `nose_refine` API'sine göre yazıldı (5 Ara öğleden önce). Bugünkü kodla çalışmayabilirler; yöntem kaydı olarak duruyorlar.

## tuning/: fit hiperparametreleri (Ava256, 16 denek)

| Betik | İş | Sonuç |
|---|---|---|
| `tune.py` | Izgara: λ_β 1e-6…1e-3, şekil bileşeni 100/200/300, burun ×1…12, göz/ağız ×1…3. Kullanım: `tune.py A` (prior × bileşen) ve `tune.py B <prior> <comp>` (ağırlıklar). Çıktı: `debug/experiments/tune_results.json`. | **kullanıldı**: `NOSE3D_FIT_PRESET=ava256` |
| `cv.py` | 5 katlı CV seçimi, denek başına tablo, `alar_flare` taraması | **kullanıldı**: burun 4.91 → 3.85 mm; flare 1.0 |
| `final_tables.py` | Ortalamaya çekme korelasyonu (hata ~ GT − FLAME ortalaması) ve legacy+2 / ava256+1 denek tablosu. Girdi: `benchmark_nose.py` raporları. | araç |
| `renders.py` | p01–p04 burun renderları (legacy +2 / ava256 +1) → `debug/fit_tune/` | araç |

## lmk_corr/: landmark düzeltmesi (Ava256, 36 denek)

Ayrıntı: `lmk_corr/README.md`. **Kullanıldı (varsayılan açık)**: CV burun 3.81 → 3.45 mm, yüz 3.62 → 3.36 mm, kötüleşen 3/36. Ofsetler CC BY-NC 4.0 (ticari olmayan); `NOSE3D_LMK_CORRECTION=off` ile kapanır.

## ab/

| Betik | İş | Sonuç |
|---|---|---|
| `ab_preset.py` | p01–p04 A/B, legacy vs ava256 (flare 1). Görünüm başına px hatası, mm ölçüler, render sayfaları → `debug/ab_preset/` | araç: ava256'da px her görünümde daha düşük, burun daha kısa ve uç daha az çıkık |

## video/: video bonusu (p05)

| Betik | İş | Sonuç |
|---|---|---|
| `ab_video.py` | Fotoğraf vs fotoğraf+video: fit px/mm, gri ve dokulu renderlar → `debug/video/` | **kullanıldı**: video fit'te, doku yalnız fotoğraf |
| `sweep.py` | Video fit ağırlığı taraması (0.1–1.0), fit belirlenimcilik kontrolü | **kullanıldı**: 0.25 (left90 +0.13 px) |
| `budget.py` | 10 s 1080p sentetik video üretir, `extract_views` süresini ölçer (`budget.py <çıktı.mp4>`) | araç: 0.83 s |
| `probe.py` | p05 fotoğraf yaw'ları ve video özellikleri | araç |

## nose_tri/: MediaPipe burun noktası üçgenleme (BAŞARISIZ)

| Betik | İş |
|---|---|
| `nose_tri.py` | 70 MP burun noktasının 2B konumları + fit kameraları → DLT + Gauss-Newton üçgenleme → yüzey yazışması + Huber → δ motoru |
| `select_idx.py` | Ön ışını FLAME burun maskesine düşen MP indekslerini seçer |
| `evaluate.py` | Sentetik (gerçek kafaya göre) ve gerçek held-out değerlendirme |
| `diag.py` | Üçgenlenen noktalar gerçek yüzeye ne kadar uzak? |
| `renders.py` | Önce/sonra renderları → `debug/nose_tri/` |

Sonuç: sentetik 4.29 → 4.51…6.22 mm (4–5/5 kötü); Ava256 4.29 → 6.09 mm. Üçgenlenen noktalar gerçek yüzeye fit yüzeyinden daha yakın değil.

## profile90/: ±90° profil siluet (BAŞARISIZ)

| Betik | İş |
|---|---|
| `nose_refine_profile90.py` | Selfie segmenter → profil eğrisi → profil kamerası poz fit'i → burun δ (chamfer + Laplasyen + simetri, ‖δ‖ ≤ 6 mm) |
| `nr_profile.py`, `gate_profile.py` | Ayrılmış-görünüm kapısı: H görünümü hariç fit, diğer yanın silueti ile δ, H'de hata |
| `oracle90.py` | Sentetik kişilerde (n01–n03) gerçek-profil üst sınırı |
| `nose_refine_profile90_with_mp3d.py` | Aynı + MediaPipe 478 3B nokta ipucu (benzerlik hizalama + Huber nokta-düzlem) |
| `validate_nose.py` | Sentetik doğrulayıcı (gerçek kafaya göre burun hatası) |

Sonuç: profil 5.19 → 5.43 mm (2/3 kötü); MP 3B ipucu 5.19 → 5.89 mm (3/3 kötü).

## edges45/: ±45° görüntü kenarı (Canny) konturu (BAŞARISIZ)

| Betik | İş |
|---|---|
| `nose_refine_edges45.py` | Mesh örtme konturunun dış profili ↔ Canny kenarı, kırpılmış uzaklık dönüşümü chamfer'ı |

Sonuç: 5.19 → 5.10…6.15 mm, kişiye göre kötüleşiyor.

## width/: kanat genişliği

| Betik | İş | Sonuç |
|---|---|---|
| `width_renders.py` | Sabit `alar_flare` +2 ile fotoğraf oranlı alar_flare karşılaştırması → `debug/width/` | Sabit flare **kullanıldı** (sonra +1'e indi). Fotoğraf oranı **başarısız**: hedefler +2…+13 mm, ZUE409'da ters yön. |

Dahil edilmeyenler:
- Ava256 veri kümesi belgelerinden indirilen yükleme/kayıt betikleri (üçüncü taraf kodu).
- Tek seferlik render/inceleme betikleri.

## deshrink/: burnu FLAME ortalamasından uzaklaştırma (BAŞARISIZ)

| Betik | İş | Sonuç |
|---|---|---|
| `deshrink_cv.py` | `nose_refine.deshrink_nose`: bantta (fit − hizalı ortalama) × k, yanal kx ayrı; k, kx ∈ {1, 1.3, 1.6, 2}; Ava256 36 denek, 5 katlı iç içe CV → `debug/deshrink/` | **başarısız**: en iyi tek ayar k 1.3 / kx 1 burun −0.16 mm ama > 0.3 mm kötüleşen 7/36, en kötü +1.39 mm; CV 3.80 → 3.74 mm, katların 3/5'inde k = 1 seçildi. Fit ile GT korelasyonu: kanat +0.83, uzunluk +0.59, uç çıkıklığı +0.32, kemer +0.07 → ölçek sinyali değil gürültüyü büyütüyor. Kanat hatası kitle kayması (−3.5 mm), kx > 1 daha da daraltıyor. `NOSE3D_NOSE_DESHRINK` = 1 (kapalı). |
