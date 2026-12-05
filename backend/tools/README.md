# backend/tools/

Sahibi: **A**. Geliştirme/hata ayıklama betikleri (sunucu bunları import etmez). Repo kökünden çalıştır:

| Betik | İş |
|---|---|
| `flame_inspect.py` | assets/ içindeki FLAME, maske, embedding ve UV dosyalarının anahtar/boyutlarını yazdırır; `flame_uv.npz` yoksa `FLAME_texture.npz`'den yalnızca `vt`/`ft`'yi çıkarır |
| `build_glb.py` | Ortalama FLAME kafası → `frontend/public/sample/head.glb` (+ `head_seams.json`), orijin gözlerin ortası |
| `render_synthetic.py` | Bilinen β ile FLAME kafasını 0°/±45° render eder → `data/synth/<ad>/` (fotoğrafsız fit testi, işaret doğrulama) |

```bash
python backend/tools/flame_inspect.py
python backend/tools/build_glb.py
```
