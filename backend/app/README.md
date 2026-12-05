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
| `video.py` | Videodan kare seçimi | D |

## Bayraklar (ortam değişkeni)

| Değişken | Varsayılan | Etki |
|---|---|---|
| `NOSE3D_FIT_PRESET` | `ava256` | `fit` hiperparametreleri. `ava256`: şekil önceli λ_β 1e-5, 100 şekil bileşeni, burun landmark ağırlığı ×8, göz/ağız ×1. `legacy`: λ_β 1e-4, 300 bileşen, burun ×3, göz/ağız ×2 (eski, 3 sentetik kişide seçilmiş ayar). `ava256`, 16 Ava256 deneğinde 5 katlı çapraz doğrulamayla seçildi: burun hatası 4.91 → 3.85 mm (dışarıda tutulan katlar), > 0.3 mm kötüleşen 2/16. Eski ayar burnu FLAME ortalamasına çekiyordu (denek başına kanat genişliği hatası ile GT'nin FLAME ortalamasından uzaklığı arasında r = −0.93). Fit süresi ~1.6 s. |
| `NOSE3D_ALAR_FLARE_MM` | `1.0` | `nose_refine` burun kanatlarını bu kadar (toplam, gerçek mm; iris ölçeğiyle fit çerçevesine çevrilir) genişletir. `0` → kapalı, fit değişmeden döner. Sabit kaydırma kitleye bağlı olduğundan (Ava256 denekleri hedef kullanıcılarımızdan demografik olarak farklı) çapraz doğrulamada hâlâ yardım eden en küçük değer seçildi: `ava256` fit'i üstünde kanat hatası \|5.4\| → \|4.5\| mm, kötüleşen 1/16. Kullanıcı arayüzündeki `alar_flare` aracı bunun üstüne uygulanır (sıfır noktası = önceli içeren model). |

**Veri notu:** Bu iki varsayılan, [Ava256](https://github.com/facebookresearch/ava-256) veri kümesinin (Meta, **CC BY-NC 4.0**) FLAME kayıtlarıyla yapılan **değerlendirme/kalibrasyon** ölçümlerinden türetildi (`tools/benchmark_nose.py`). Ava256 verisi depoda yoktur ve hiçbir modele eğitim verisi olarak girmez; yalnızca hata ölçmek ve birkaç hiperparametreyi seçmek için kullanıldı (önceden eğitilmiş modeller + kişi başına optimizasyon). Ticari kullanımda bu değerlendirme verisinin lisansı ayrıca gözden geçirilmelidir.
