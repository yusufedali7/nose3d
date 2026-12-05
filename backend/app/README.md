# backend/app/

FastAPI uygulaması ve işlem hattı modülleri. Her dosyanın başında sahibi yazılıdır.

| Dosya | İş | Sahibi |
|---|---|---|
| `main.py` | FastAPI uç noktaları | B |
| `check.py` | Fotoğraf kontrolleri | D + B |
| `landmarks.py` | MediaPipe landmark | A |
| `flame_model.py` | FLAME yükleme | A |
| `fit.py` | Çok açılı fit | A |
| `nose_refine.py` | "nose" adımı: sabit kanat genişliği önceli (`alar_flare` +1 mm) + δ motoru | A |
| `scale.py` | İris/göz mesafesiyle metrik ölçek | B |
| `texture.py` | UV doku pişirme | B |
| `export.py` | trimesh GLB + nose_regions.json | B |
| `nose_regions.py` | Burun bölgeleri tanımı | C + A |
| `video.py` | Videodan kare seçimi (taslak) | D |
| `video_frames.py` | Video bonusu: fotoğrafların kapsamadığı yaw kutularından (±15, ±30, ±50–65) en keskin kareler → fit için ek görünümler (doku yalnızca fotoğraflardan) | A |

## Bayraklar (ortam değişkeni)

| Değişken | Varsayılan | Etki |
|---|---|---|
| `NOSE3D_FIT_PRESET` | `ava256` | `fit` hiperparametreleri. `ava256`: şekil önceli λ_β 1e-5, 100 şekil bileşeni, burun landmark ağırlığı ×8, göz/ağız ×1. `legacy`: λ_β 1e-4, 300 bileşen, burun ×3, göz/ağız ×2 (eski, 3 sentetik kişide seçilmiş ayar). `ava256`, 16 Ava256 deneğinde 5 katlı çapraz doğrulamayla seçildi: burun hatası 4.91 → 3.85 mm (dışarıda tutulan katlar), > 0.3 mm kötüleşen 2/16. Eski ayar burnu FLAME ortalamasına çekiyordu (denek başına kanat genişliği hatası ile GT'nin FLAME ortalamasından uzaklığı arasında r = −0.93). Fit süresi ~1.6 s. |
| `NOSE3D_ALAR_FLARE_MM` | `1.0` | `nose_refine` burun kanatlarını bu kadar (toplam, gerçek mm; iris ölçeğiyle fit çerçevesine çevrilir) genişletir. `0` → kapalı, fit değişmeden döner. Sabit kaydırma kitleye bağlı olduğundan (Ava256 denekleri hedef kullanıcılarımızdan demografik olarak farklı) çapraz doğrulamada hâlâ yardım eden en küçük değer seçildi: `ava256` fit'i üstünde kanat hatası \|5.4\| → \|4.5\| mm, kötüleşen 1/16. Kullanıcı arayüzündeki `alar_flare` aracı bunun üstüne uygulanır (sıfır noktası = önceli içeren model). |
| `NOSE3D_VIDEO_FIT_WEIGHT` | `0.25` | **Video bonusu.** `/reconstruct`'a video gelirse her zaman işlenir: `video_frames` en fazla 6 kare seçer (~0.15 s aralık, bulanık/yüzsüz kareler atılır; 10 s 1080p ≈ 0.8 s) ve bunlar fit'e bu ağırlıkla (fotoğraf görünümü = 1; videonun tek ortak odağıyla) ek landmark görünümü olarak girer. `0` → kareler fit'e girmez. 0.25 seçimi (p05, tek videolu kişi): ön/±45 fotoğraf px hatası 0.06–0.21 düştü, left90 +0.13 px arttı, şekil farkı ≤ 1.3 mm; ağırlık arttıkça left90 daha çok bozuluyor (1.0'da +0.42). Video kullanılamazsa (bozuk, kısa, yüz yok, fotoğrafların kapsamadığı açıda net kare yok) uyarı: "Video kullanılamadı, sadece fotoğraflar kullanıldı"; istek asla videodan dolayı düşmez. |
| `NOSE3D_VIDEO_TEXTURE_WEIGHT` | `0` | Video karelerinin dokudaki ağırlığı (yalnızca `NOSE3D_VIDEO_FIT_WEIGHT > 0` iken; göz ve burun deliği her zaman yalnızca ön fotoğraftan). **Doku yalnızca fotoğraflardan:** telefon videoları düşük çözünürlüklü/sıkıştırılmış (p05: 352×624) ve hareket bulanıklığı taşır; p05'te dokuya 0.5 ağırlıkla katıldığında ±45/yan görünümde dikiş, çift ağız köşesi ve yanak/kulakta bulanıklık oluştu. |
| `NOSE3D_TEXTURE_V3` | `1` | **Doku v3, görünmeyen bölgeler.** Mesh silüetine yakın örnekler zayıflar (arka plan/duvar sızmaz). Yatık açıdan az görülen texel fotoğraf rengi yerine doldurmaya geçer (çizgi çizgi leke olmaz). Boyun/kulakta cilde uzak renkler reddedilir (tişört, yaka). Görülmeyen yerler mesh üzerinde doldurulur: kafa üstü saç rengi (görülen koyu scalp texel'lerinin medyanı; yoksa cilt), geri kalan yanak medyanı cilt rengi. `0` → v2 (UV'de bulanık uzatma + ortalama renk). `NOSE3D_DEBUG=1` iken `debug/texture_confidence.png` (beyaz = fotoğraftan, siyah = doldurulan). |

**Veri notu:** Bu iki varsayılan, [Ava256](https://github.com/facebookresearch/ava-256) veri kümesinin (Meta, **CC BY-NC 4.0**) FLAME kayıtlarıyla yapılan **değerlendirme/kalibrasyon** ölçümlerinden türetildi (`tools/benchmark_nose.py`). Ava256 verisi depoda yoktur ve hiçbir modele eğitim verisi olarak girmez; yalnızca hata ölçmek ve birkaç hiperparametreyi seçmek için kullanıldı (önceden eğitilmiş modeller + kişi başına optimizasyon). Ticari kullanımda bu değerlendirme verisinin lisansı ayrıca gözden geçirilmelidir.
