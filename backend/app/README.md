# backend/app/

FastAPI uygulaması ve işlem hattı modülleri. Her dosyanın başında sahibi yazılıdır.

| Dosya | İş | Sahibi |
|---|---|---|
| `main.py` | FastAPI uç noktaları | B |
| `check.py` | Fotoğraf kontrolleri | D + B |
| `landmarks.py` | MediaPipe landmark | A |
| `flame_model.py` | FLAME yükleme | A |
| `fit.py` | Çok açılı fit | A |
| `nose_refine.py` | "nose" adımı: sabit kanat genişliği önceli (`alar_flare` +2 mm) + δ motoru | A |
| `scale.py` | İris/göz mesafesiyle metrik ölçek | B |
| `texture.py` | UV doku pişirme | B |
| `export.py` | trimesh GLB + nose_regions.json | B |
| `nose_regions.py` | Burun bölgeleri tanımı | C + A |
| `video.py` | Videodan kare seçimi | D |

## Bayraklar (ortam değişkeni)

| Değişken | Varsayılan | Etki |
|---|---|---|
| `NOSE3D_ALAR_FLARE_MM` | `2.0` | `nose_refine` burun kanatlarını bu kadar (toplam, gerçek mm; iris ölçeğiyle fit çerçevesine çevrilir) genişletir. `0` → kapalı, fit değişmeden döner. Gerekçe: Ava256 gerçek değerli benchmark'ında (`tools/benchmark_nose.py run --variants baseline pipeline`) fit'in kanatları 5/6 kişide dar (ort. −2.7 mm); +2 mm ile kanat hatası \|3.5\| → \|2.6\| mm, burun hatası değişmez (4.29 mm), hiçbir denek > 0.5 mm kötüleşmez. Kullanıcı arayüzündeki `alar_flare` aracı bunun üstüne uygulanır (sıfır noktası = önceli içeren model). |
