# backend/app/

FastAPI uygulaması ve işlem hattı modülleri. Her dosyanın başında sahibi yazılıdır.

| Dosya | İş | Sahibi |
|---|---|---|
| `main.py` | FastAPI uç noktaları | B |
| `check.py` | Fotoğraf kontrolleri | D + B |
| `landmarks.py` | MediaPipe landmark | A |
| `flame_model.py` | FLAME yükleme | A |
| `fit.py` | Çok açılı fit | A |
| `nose_refine.py` | Siluet kaybı | A |
| `scale.py` | İris/göz mesafesiyle metrik ölçek | B |
| `texture.py` | UV doku pişirme | B |
| `export.py` | trimesh GLB + nose_regions.json | B |
| `nose_regions.py` | Burun bölgeleri tanımı | C + A |
| `video.py` | Videodan kare seçimi | D |
