# backend/tools/

Sahibi: **A**. Geliştirme/hata ayıklama betikleri (sunucu bunları import etmez). Repo kökünden çalıştır:

| Betik | İş |
|---|---|
| `flame_inspect.py` | assets/ içindeki FLAME, maske, embedding ve UV dosyalarının anahtar/boyutlarını yazdırır; `flame_uv.npz` yoksa `FLAME_texture.npz`'den yalnızca `vt`/`ft`'yi çıkarır |
| `build_glb.py` | Ortalama FLAME kafası → `frontend/public/sample/head.glb` (+ `head_seams.json`), orijin gözlerin ortası |
| `render_synthetic.py` | Bilinen β ile FLAME kafasını 0°/±45° render eder → `data/synth/<ad>/` (fotoğrafsız fit testi, işaret doğrulama) |
| `debug_overlay.py` | `data/dev/<kişi>` → `debug/<kişi>/<görünüm>_overlay.png`: tespit (yeşil, gri = kullanılmayan uzak yan), FLAME izdüşümü (kırmızı), tel kafes. Varsayılan rijit fit; `--full` şekil de |
| `run_fit.py` | `data/dev/<kişi>` → landmark + fit + overlay + `debug/<kişi>/fitted.glb` (+ `_seams.json`), `fit.json`, süre çıktısı |
| `eval_heldout.py` | Gerçek kişide ayrılmış görünüm testi: {front,±45} veya leave-one-out ile fit → right90/left90 izdüşümü (şekil dondurulmuş poz fit), tüm/burun landmark px, burun ucu/subnasale kayması (iris ile mm), overlay `debug/<kişi>/heldout/` |
| `pick_nose_anchors.py` | Ortalama FLAME kafasında burun anchor'larını otomatik seçer → `backend/app/nose_anchors.json` (yalnızca indeksler) + `debug/nose_anchors.png` (ön/profil/alt, etiketli) |
| `render_nose_tools.py` | 12 burun aracının ağırlık haritası + min/önce/max görüntüleri → `debug/tools/<araç>.png`; `--glb <fit kafası>` ile kişide (yalnızca yerel) |
| `robustness.py` | Sağlamlık turu: kişi klasörleri → `/reconstruct` (kapı: dokulu model, < 10 s, 12 araç, çökme yok) + aynı fonksiyonlarla görünüm başına MediaPipe/fit yaw ve px hata → `debug/robustness/report.md`, `<kişi>_views.jpg` (foto üstte, model altta; sağ90 … sol90), fit overlay'leri. Sunucu çalışıyor olmalı; çıktı yüz içerir, commit edilmez |
| `export_nose_golden.py` | TS burun aracı portu için altın veri → `frontend/src/lib/__fixtures__/noseTools.golden.json` (ortalama + rastgele β kafası; gönüllü verisi yok) |

```bash
python backend/tools/flame_inspect.py
python backend/tools/build_glb.py
python backend/tools/render_synthetic.py --out data/synth/s01 --seed 1
python backend/tools/run_fit.py data/synth/s01        # veya data/dev/p01
python backend/tools/debug_overlay.py data/dev/p01    # yalnızca rijit; --full ile şekil de
python backend/tools/pick_nose_anchors.py
python backend/tools/render_nose_tools.py             # --glb backend/outputs/<id>/head.glb --only core
cd backend && python tools/robustness.py ../data/dev --out ../debug/robustness   # sunucu :8000'de açık
```
