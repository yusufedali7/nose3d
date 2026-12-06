# nose3d

Fotoğraftan 3D burun simülasyonu — Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht, 5–6 Aralık 2026).

3 telefon fotoğrafından (ön, sağ 45°, sol 45°) dokulu FLAME kafa üretir; burnu tarayıcıda mm/derece kaydırıcılarla düzenler, öncesi/sonrasını karşılaştırır.

**Bu araç tıbbi karar yerine geçmez.**

- Plan (tek doğru kaynak): [docs/HACKATHON_PLAN.md](docs/HACKATHON_PLAN.md)
- Kurulum, donanım, lisanslar, mimari: [docs/README_draft.md](docs/README_draft.md)
- API ve veri sözleşmeleri: [contracts/](contracts/)
- Ajan kuralları: [CLAUDE.md](CLAUDE.md) / [AGENTS.md](AGENTS.md)

## Doğruluk ve yöntem

**Hazır modeller + kişi başına optimizasyon, model eğitimi yok.**

İşlem hattı (kişi başına, RTX 5060 Ti'da ~9 s: fit ~1.6 s, yoğun fit ~4 s, doku + dolgu ~3.4 s):
1. **MediaPipe Face Landmarker**: her fotoğrafta 478 yüz noktası; FLAME'e karşılık gelen 105 nokta kullanılır.
2. **Çok açılı FLAME fit'i** (FLAME 2023 Open): tüm görünümlerde poz + odak + şekil (100 bileşen) birlikte optimize edilir.
   `ava256` ön ayarı (zayıf şekil önceli, burun noktalarına ×8 ağırlık) ve **landmark düzeltmesi** (MediaPipe noktası ile
   FLAME noktası arasındaki sistematik kayma; 40 nokta, Ava256 ortalaması).
3. **Yoğun fit** (RealDenseFace ViT-S, hazır ağırlıklar, yalnızca çıkarım): ağ her fotoğrafta FLAME'in 5023 noktasının
   görüntüdeki yerini tahmin eder; şekil, 2. adımın kameralarından başlayarak tüm görünümlerde birlikte bu noktalara
   optimize edilir. Sonuç şüpheliyse (|β| > 12 ya da ortalama hata yüz genişliğinin %4'ünden büyük) 2. adımın fit'i kalır.
   `NOSE3D_DENSE=0` ile kapanır.
4. **Burun kanat genişliği +1 mm**: fit kanatları sistematik olarak dar çıkarıyor (sabit, en küçük yardımcı değer).
5. **Doku**: fotoğraflardan UV dokusu (ön, ±45°) + görülmeyen bölge dolgusu (ayna, saç/boyun/kulak rengi; görülen piksel değişmez).
6. **GLB** + burun bölgeleri (`nose_regions.json`) → tarayıcıda mm/derece araçları.

Video (bonus): videodan en fazla 6 kare seçilir ve **fit'e** düşük ağırlıkla (0.25) girer; doku yalnızca fotoğraflardan gelir.

### Ölçüm: Ava256 benchmark (gerçek 3B tarama; CC BY-NC 4.0, yalnızca değerlendirme)

Ortalama yüzey hatası, hizalama sonrası (mm, düşük daha iyi):

| Ayar | Burun | Yüz |
|---|---|---|
| Eski ayar (`legacy`, 16 denek) | 4.91 | 3.79 |
| `ava256` ön ayarı (36 denek) | 3.81 | 3.62 |
| + landmark düzeltmesi (36 denek, 6 katlı çapraz doğrulama) | 3.45 | 3.36 |
| Tam işlem hattı, yoğun fit kapalı (RealDenseFace'in 13 doğrulama deneği) | 3.44 | 3.21 |
| Tam işlem hattı, **yoğun fit açık** (aynı 13 denek) | **2.30** | **2.73** |

Ön ayar 16 denekte 5 katlı çapraz doğrulamayla seçildi; landmark düzeltmesi 36 denekte 6 katlı çapraz doğrulamayla
ölçüldü (düzeltme yalnızca eğitim katlarından hesaplanır). Düzeltmeyle kötüleşen: 3/36 denek, hiçbiri > 0.3 mm.
Yoğun fit yalnızca RealDenseFace'in **doğrulama** deneklerinde ölçüldü (ağ eğitim deneklerini gördü, onlar sayılmaz):
> 0.3 mm kötüleşen 0/13, iyileşen 10/13, yedeğe düşen 0/13. Kanat genişliği hatası |3.0| → |1.9| mm, uzunluk |2.4| → |1.5| mm.
Gönüllülerimizde ve London Set'te kişi başına süre ~5.5 → ~9 s; render'larda tuhaf burun yok.

**Hâlâ zayıf:** burun ucu çıkıklığı ve sırt kemeri yoğun fit'le de ortalama buruna yakın kalıyor (uç çıkıklığında fit hatası ≈ gerçek
değerin ortalamadan farkı: kişiye özgü kısım geri kazanılmıyor). Kanat genişliği ve burun uzunluğu kısmen kişiye özgü.

### Denenip bırakılanlar (hepsi ölçüldü, hepsi burun hatasını artırdı)

- **±45° görüntü kenarları (kontur)**: sentetik 3 kişide 5.19 → 5.10…6.15 mm; tutarsız.
- **MediaPipe derinliği (3B noktalar)**: sentetik 3 kişide 5.19 → 5.89 mm, 3/3 kişide kötü; MediaPipe derinliği metrik değil.
- **90° profil silueti**: sentetik 3 kişide 5.19 → 5.43 mm, 2/3 kötü; segmentasyon ve poz hatası burun ucunda birkaç mm.
- **Burun noktalarının üçgenlemesi (±45°)**: Ava256'da 4.29 → 6.09 mm; üçgenlenen noktalar gerçek yüzeye fit'ten yakın değil.
- **Ortalamaya çekmeyi geri alma (de-shrinkage)**: 7/36 denek > 0.3 mm kötü; uç ve kemerde fit–gerçek korelasyonu
  0.32 / 0.07, büyütülen şey gürültü.

### Kitle uyarısı

Ava256 denekleri bizim kullanıcılarımızdan farklı bir kitle. Bu yüzden yalnızca **denekler arasında tutarlı** düzeltmeler
tutuldu (değişkenliği yüksek landmark'lar ve kitleye bağlı sabit kaydırmalar dışarıda). Sonuçlar ayrıca kendi
8 gönüllümüzde ve Face Research Lab London Set'in 20 kişisinde **görsel olarak** (ön, ±45°, profil, burun yakın plan) kontrol edildi.

## 12:30 test çalıştırması (komutlar)

Desktop'ta (RTX), repo kökünden; backend kendi terminalinde açık olmalı (`http://localhost:8000`):

> Python yolu: desktop'ta `C:\nose3d\venv\Scripts\python`, laptoplarda `backend/.venv/Scripts/python`. Aşağıdaki komutlarda kendi makinenizdekini kullanın.

```bash
# 0) Prova (kayıt denemesi): data/dev/p01 … p05, her kişi için başlangıç/bitiş saati yazılır
C:\nose3d\venv\Scripts\python scripts/run_test_set.py --dry-run      # desktop
backend/.venv/Scripts/python scripts/run_test_set.py --dry-run       # laptop

# 1) Gizli set geldiğinde: önce KİŞİ 1 (zorunlu, 10 dk sınırı), sonra 2 ve 3 — tek komut sırayla çalıştırır
C:\nose3d\venv\Scripts\python scripts/run_test_set.py <gizli_set_klasörü> --yes      # desktop (test günü komutu)
backend/.venv/Scripts/python scripts/run_test_set.py <gizli_set_klasörü> --yes       # laptop

# Yalnızca bir kişi
backend/.venv/Scripts/python scripts/run_test_set.py <gizli_set_klasörü> --person <ad> --yes
```

- Dosya adları Türkçe/İngilizce olabilir (ön/front, sağ/right, sol/left, 45/çapraz, **yan = profil (90°)**, 90/profil; jpg/png/heic, mp4/mov). **Adı anlaşılmayan dosyalar (IMG_1234.jpg, WhatsApp Image …) MediaPipe yaw'ına göre atanır**: en cepheden = ön, yaw > 0 = sağ, < 0 = sol, taraftaki büyük |yaw| = 90°, küçüğü = 45°; yüz bulunamayan (gerçek profil) dosyalar dosya sırasıyla. Seçilen eşleme yazdırılır. Araç **hiç soru sormaz ve ad yüzünden hiçbir kişiyi atlamaz**; `--yes` eski komutlarla uyumluluk için durur.
- Çıktı: `outputs/testrun/<kişi>/` → `head.glb`, `changes.json`, `nose_regions.json`, `response.json`, `timing.json`; özet `outputs/testrun/timing.csv` (git'e girmez). Yüklemeden önce bu klasörü kontrol et.
- API'ye ulaşılamazsa araç işlem hattını kendi sürecinde çalıştırır ve bunu büyük harflerle yazar.
- Ayrıntı: [scripts/README.md](scripts/README.md)

## Test verileri (yalnızca test; depoda yok, ürüne girmez)

| Veri | Kaynak ve lisans | Nerede | Araç |
|---|---|---|---|
| Face Research Lab London Set | DeBruine & Jones (2017), figshare doi:10.6084/m9.figshare.5047666. Figshare kaydında lisans alanı boş. Katılımcılar fotoğraflarının laboratuvar/web çalışmalarında ve araştırmayı göstermek için kullanılmasına onay verdi. Kaynak gösterilerek, yalnızca test amaçlı kullanılır. | `data/london/` | `backend/tools/london_prepare.py`, `london_sheets.py` |
| RealDenseFace-Ava256 | CC BY-NC 4.0, değerlendirme/kalibrasyon; ürüne 40 ortalama landmark ofseti girer (aşağıya bakın) ve yoğun fit ağı bu veriyle eğitilmiş — ticari olmayan | `data/benchmark/ava256/` | `backend/tools/benchmark_nose.py`, `backend/tools/experiments/lmk_corr/` |

Landmark correction: 40 averaged landmark offsets derived from Ava256 (CC BY-NC 4.0) — non-commercial; can be switched off with NOSE3D_LMK_CORRECTION=off. CV result: nose 3.81 → 3.45 mm, face 3.62 → 3.36 mm (36 subjects). Dosya: `backend/app/lmk_correction.json`.

Yüz fotoğrafları, üretilen kafalar ve karşılaştırma sayfaları (`debug/`) commit edilmez.

Dense fit (RealDenseFace, `backend/app/dense_fit.py`, `backend/app/rdf/`): code and weights MIT (Li Linzhou), weights trained on
Ava256 (CC BY-NC 4.0) → treat as non-commercial; the ViT backbone is DINOv3 (Meta, DINOv3 License). Weights are not in the
repo (`scripts/download_assets.md`). On by default; NOSE3D_DENSE=0 disables it. Validation (13 RealDenseFace validation
subjects): nose 3.44 → 2.30 mm, 0/13 worse by > 0.3 mm.
