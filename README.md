# nose3d

Fotoğraftan 3D burun simülasyonu — Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht, 5–6 Aralık 2026).

3 telefon fotoğrafından (ön, sağ 45°, sol 45°) dokulu FLAME kafa üretir; burnu tarayıcıda mm/derece kaydırıcılarla düzenler, öncesi/sonrasını karşılaştırır.

**Bu araç tıbbi karar yerine geçmez.**

- Plan (tek doğru kaynak): [docs/HACKATHON_PLAN.md](docs/HACKATHON_PLAN.md)
- Kurulum, donanım, lisanslar, mimari: [docs/README_draft.md](docs/README_draft.md)
- API ve veri sözleşmeleri: [contracts/](contracts/)
- Ajan kuralları: [CLAUDE.md](CLAUDE.md) / [AGENTS.md](AGENTS.md)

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
| RealDenseFace-Ava256 | CC BY-NC 4.0, değerlendirme/kalibrasyon; ürüne yalnızca 40 ortalama landmark ofseti girer (aşağıya bakın) — ticari olmayan | `data/benchmark/ava256/` | `backend/tools/benchmark_nose.py`, `backend/tools/experiments/lmk_corr/` |

Landmark correction: 40 averaged landmark offsets derived from Ava256 (CC BY-NC 4.0) — non-commercial; can be switched off with NOSE3D_LMK_CORRECTION=off. CV result: nose 3.81 → 3.45 mm, face 3.62 → 3.36 mm (36 subjects). Dosya: `backend/app/lmk_correction.json`.

Yüz fotoğrafları, üretilen kafalar ve karşılaştırma sayfaları (`debug/`) commit edilmez.
