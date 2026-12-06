# lmk_corr/: landmark düzeltmesi (VARSAYILAN AÇIK)

MediaPipe noktası ile FLAME embedding noktası arasında landmark başına sistematik 3B kayma, RealDenseFace-Ava256'nın
36 deneğinden (CC BY-NC 4.0 → **ticari olmayan**). Ürüne yalnızca ortalama ofsetler girer: `backend/app/lmk_correction.json`
(105 × 3 mm, 40 landmark sıfırdan farklı). Ham Ava256 verisi ve artıklar depoda yok (`data/`, `debug/lmk_corr/`).
Kapatma: `NOSE3D_LMK_CORRECTION=off`.

| Betik | İş |
|---|---|
| `lmk_corr.py` | Düzeltmesiz fit → landmark başına artık, yayılım tablosu (`spread.csv`), 6 katlı CV (τ × α ızgarası); `--write τ α` → `app/lmk_correction.json` |
| `our_people.py` | data/dev kişilerinde düzeltmesiz / düzeltmeli: px hatası, burun ölçüleri, vertex kayması |

Seçim: tutarlılık c = ‖μ‖ / yayılım ≥ τ olan landmark'lar düzeltilir (yayılımı yüksek, denekten deneğe değişen landmark'lar
dışarıda). τ = 1, α = 1 seçildi.

Sonuç (6 katlı CV, 36 denek; μ, yayılım ve seçim yalnızca eğitim katlarından):
- burun 3.81 → 3.45 mm, yüz 3.62 → 3.36 mm; kanat genişliği |hata| 4.69 → 3.98 mm; uzunluk, çıkıklık, kemer ≈ aynı
- kötüleşen 3/36 (> 0.1 mm 1, > 0.3 mm 0; en kötü +0.21 mm), iyileşen 25/36; eski 16 denekte 1/16 kötüleşen
- τ = 0 (105 landmark): burun −0.72 mm ama > 0.3 mm kötüleşen 4/36 → kapıdan geçmedi
- bizim kişiler (p01–p06, p08): renderlarda belirgin kötüleşme yok; px hatası her görünümde 0.3–1.7 px artar
  (beklenen: düzeltme model noktalarını MediaPipe noktalarından bilerek uzaklaştırır)
