# scripts/

Sahibi: **B**.

- `run_test_set.py` — 12:30 gizli test çalıştırıcısı: klasör (kişi alt klasörleri ya da ad önekli gevşek dosyalar) → dosya adından görünüm eşleme (TR/EN) → Kişi 1 önce, sonra 2–3 → kişi başına `/reconstruct` → `outputs/testrun/<kişi>/` (GLB, `changes.json`, `nose_regions.json`, yanıt, süre) + `timing.csv`. API yoksa süreç içi yedek; `--dry-run` = `data/dev/pNN` provası; adı anlaşılmayan dosyalar yaw ile atanır; `--person`, `--yes`, `--api`, `--out`. Bir kişinin hatası diğerlerini durdurmaz.
- `smoke_e2e.py` — tek komutla varlık + embedding doğrulama + pytest + uçtan uca `/reconstruct` + çıktı denetimi.
- `prepare_ava256.py` — RealDenseFace-Ava256 → test kişi klasörleri + gerçek FLAME (`gt.npz`); yalnızca değerlendirme.
- `make_flame_uv.py` — `FLAME_texture.npz`'den yalnızca UV (`vt`, `ft`) ile `flame_uv.npz`.
- `download_assets.md` — FLAME / MediaPipe / embedding varlıkları ve değerlendirme veri setleri (link + komut).
