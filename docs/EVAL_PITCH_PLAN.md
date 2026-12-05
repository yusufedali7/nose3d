# nose3d — Denetim (eval) sistemi, Codex kurulumu ve özgün pazarlama

Bu dosya üç şey verir: (1) Codex'u repoya güvenli bağlama, (2) önerilen sistemleri ölçerek denetleme düzeni ve dosya yapısı, (3) özgün pazarlama anlatısı. Sonunda yapıştırılacak hazır prompt'lar var.

---

## 1. Codex + Claude Code aynı repoda (çakışmadan)

Kural: **Claude Code üretir, Codex denetler.** Aynı dalda aynı anda ikisi çalışmaz.

```bash
# Ana klasör (Claude Code burada, b-texture dalında)
cd nose3d

# Codex için ayrı çalışma klasörü + ayrı dal (aynı repo, ayrı dosyalar)
git fetch origin
git worktree add ../nose3d-codex -b codex/eval origin/main
cd ../nose3d-codex
codex            # Codex CLI bu klasörde başlar; AGENTS.md'yi otomatik okur
```

- Codex yalnızca `eval/` ve `docs/` altına yazar. `backend/app/` ve `frontend/src/` dosyalarını değiştirmez, sadece okur ve çalıştırır.
- Her ikisi de `main`'e doğrudan push etmez, PR açar. Birleştirmeden önce `git pull --rebase`.
- Codex bulut sürümünü kullanacaksan GitHub bağlantısı için repo erişimi vermen gerekir. Yüz fotoğrafları ve FLAME dosyaları asla repoya girmez; bunlar sadece masaüstünde `data/` ve `backend/assets/` altında durur.

---

## 2. Dosya yapısı (eklenecekler)

```
nose3d/
├─ eval/                          # SAHİBİ: B + Codex (denetim)
│  ├─ README.md                   # nasıl çalıştırılır, kapı kriterleri
│  ├─ candidates.yaml             # aday sistemler: lisans, kurulum, süre sınırı, sonuç
│  ├─ scorecard.py                # tüm metrikleri toplar → reports/scorecard.md
│  ├─ runners/
│  │  ├─ run_baseline.py          # bizim işlem hattı (MediaPipe + çoklu görünüm fit)
│  │  ├─ run_smirk.py             # aday: hızlı başlangıç şekli (iskele, 60 dk sınırı)
│  │  └─ NOTES_pixel3dmm.md       # aday: sadece notlar (cu128 derleme riski)
│  ├─ metrics/
│  │  ├─ reprojection.py          # yeniden izdüşüm hatası (px; göz mesafesine oranlı)
│  │  ├─ nose_ratios.py           # kanat/yüz, kanat/kantal, uzunluk/yükseklik, uç sapması
│  │  ├─ caliper_mae.py           # modelden ölçülen mm ↔ kumpas mm (ortalama mutlak hata)
│  │  ├─ slider_accuracy.py       # +2 mm kaydırınca gerçekten 2 mm oynuyor mu, simetri
│  │  ├─ repeatability.py         # aynı kişinin 3 farklı çekiminde oranlar ne kadar oynuyor
│  │  └─ timing.py                # adım adım süre (p50 / p95)
│  ├─ tests/                      # metriklerin kendi birim testleri (sentetik veri)
│  └─ reports/                    # çıktı özetleri (.md commit edilir; ham veri gitignore)
├─ backend/app/suggest.py         # SONRA (v0.2+): oran → mm öneri motoru
├─ contracts/suggestions.schema.json   # SONRA: öneri JSON biçimi
└─ docs/
   ├─ PITCH.md                    # pazarlama/sunum anlatısı (SAHİBİ: D)
   ├─ LICENSES.md                 # her model/kütüphane: lisans, ticari mi, kullanıyor muyuz
   └─ slides/outline.md           # 5–7 slayt iskeleti
```

Not: `eval/` yeni klasör olduğu için CLAUDE.md ve AGENTS.md'ye "Sahiplik" satırı eklenmeli: `eval/ = B + Codex (kod değiştirmez, ölçer)`.

---

## 3. Adayları nasıl kontrol ederiz

### 3.1 Kapı kriterleri (aday ancak hepsini geçerse ana hatta girer)
1. **Kurulum:** RTX 5060 Ti (cu128) üzerinde en fazla 60 dakikada çalışır. Olmazsa `candidates.yaml` içinde `durum: reddedildi, neden: ...` yazılır ve bırakılır.
2. **Lisans:** Ticari kullanıma izin veriyor mu? `docs/LICENSES.md` satırı doldurulmadan hiçbir aday birleştirilmez. MICA, VGGT orijinal ağırlıkları, FaceLift ağırlıkları ticari değildir.
3. **Hız:** Bir kişi için ek süre ≤ 10 sn (GPU). Toplam hedef <60 sn bozulmaz.
4. **Fayda:** Aynı holdout setinde mevcut taban çizgisine göre en az bir metriği iyileştirir (aşağıda), hiçbirini kötüleştirmez.
5. **Sözleşme:** 5023 vertex, metre, Y yukarı / Z öne, API şeması değişmez.

### 3.2 Metrikler (hepsi sayı üretir, sunumda sadece ölçtüğümüz sayı söylenir)
| Metrik | Ne ölçer | Girdi |
|---|---|---|
| Yeniden izdüşüm hatası | Fit edilen mesh noktaları fotoğraftaki landmark'lara ne kadar yakın (göz mesafesine oranlı) | holdout foto + landmark |
| Kumpas MAE | Modelden ölçülen kanat genişliği ve burun uzunluğu ↔ kumpasla ölçülen (mm) | D'nin kumpas ölçümleri |
| Kaydırıcı doğruluğu | +2 mm istenince tepe noktası tam 2 mm hareket etti mi; sol/sağ simetri; uç değerlerde delik/yırtık yok | model + nose_regions.json |
| Tekrarlanabilirlik | Aynı kişinin 3 ayrı çekiminde burun oranları ne kadar oynuyor (standart sapma) | ≥3 çekim/kişi |
| Süre | Adım adım ms, p50 ve p95 | steps_ms logları |
| Profil örtüşmesi | ±90° fotoğraf silüeti ile modelin profil silüeti (görsel, jüriye kanıt) | profil foto |
| Öneri tutarlılığı | Öneri uygulanınca ilgili oran hedef aralığa **yaklaşıyor** mu (tek yönlü) | suggest.py çıktısı |

### 3.3 Karar tablosu (`eval/reports/scorecard.md` otomatik üretir)
Her aday için: kurulum süresi, lisans, ek süre, her metrikte taban çizgisine fark, KARAR (al / sonra / reddet).

---

## 4. Özgün pazarlama anlatısı (docs/PITCH.md taslağı)

**Tek cümle:** "Klinik donanımı olmadan, telefon fotoğrafından, her kaydırıcısı gerçek milimetre olan ve her önerisi açıklanabilen 3D burun simülasyonu."

**Neden özgün (rakip karşılaştırması):**
| | Filtre / üretken uygulamalar | Ticari 3D sistemler (Vectra, Crisalix) | nose3d |
|---|---|---|---|
| Girdi | 1 foto | özel kamera ya da 3 selfie, kapalı servis | 3 telefon fotoğrafı |
| Değişiklik | Görüntü uydurur (kemik/kıkırdak/hava yolunu dikkate almaz) | Kapalı, lisans ücretli | Parametrik, mm cinsinden, sınırlı aralık |
| Açıklanabilirlik | Yok | Sınırlı | Her öneri ölçüme dayanır, gerekçesi yazılır |
| Veri | Buluta gider | Buluta/ürün sunucusuna gider | Klinikte yerel çalışabilir, fotoğraf dışarı çıkmaz |
| Lisans | Belirsiz | Kapalı | Açık modeller, lisans tablosu şeffaf |

**Sunumda vurgulanacak 4 şey:**
1. **Simülasyon, üretim değil:** Yapay zeka şekli çıkarır ve ölçer; düzenleme deterministik ve ölçülebilir (oyun karakter yaratma ekranı gibi). Aynı girdi her zaman aynı sonucu verir.
2. **Açıklanabilir öneri:** Burun oranları (kanat/yüz genişliği, kanat/kantal arası, uzunluk/yükseklik, uç sapması) hesaplanır, referans aralığa uzaklık mm'ye çevrilir: "kanat tabanı −2 mm, çünkü oran 0,24, referans ≈0,20". Karar hekimde.
3. **Gizlilik ve hız:** Yerelde çalışır, fotoğraf internete gitmez; hedef 1 dakika altı. Sağlık verisi hassas olduğu için bu bir satış argümanı (KVKK'ya uyum detayını hukuk görüşüyle netleştirin, sunumda "uyumlu" diye iddia etmeyin).
4. **Dürüst sınırlar:** Tek cerrahi sonucu vaat etmez, ölçek varsayımı (göz bebeği ≈ 63 mm), ne zaman hata verir, tıbbi karar yerine geçmez.

**Kurallar (güvenilirlik için):**
- Sunumda yalnızca **ölçtüğümüz** sayı geçer (kumpas MAE, süre, test sayısı). Ölçmediğimiz doğruluk iddiası yok.
- "Model eğittik" denmez: önceden eğitilmiş modeller + kişi başına optimizasyon.
- Rakip isimleri nesnel anılır, kötülenmez.

**Gelir fikri (tek slayt, iddiasız):** Klinik başına yerel kurulum lisansı ya da danışma randevusu başına kullanım; hasta beklentisini hekimle ortak bir görselde hizalamak ana değer.

---

## 5. Hazır prompt'lar

### 5.1 Claude Code (kuran) — `eval/` iskeleti ve PITCH taslağı
```
nose3d reposunda yeni dal aç: `eval/harness` (main'den). Önce AGENTS.md, docs/HACKATHON_PLAN.md ve docs/EVAL_PITCH_PLAN.md (varsa; yoksa bu metni oku) dosyalarını oku.

Görev: SADECE aşağıdakileri kur. backend/app ve frontend/src dosyalarına DOKUNMA.
1. eval/ klasörünü dosya yapısındaki gibi oluştur (README, candidates.yaml, scorecard.py, runners/, metrics/, tests/, reports/.gitkeep).
2. metrics/ içindeki her dosyayı gerçekle ve sentetik verili birim testi yaz:
   - slider_accuracy.py: nose_regions.json + vertex dizisi alır; araç değeri uygulandığında tepe noktasının hareketini mm cinsinden döndürür; simetri farkını ve en büyük komşu kenar uzamasını raporlar.
   - nose_ratios.py: 478 MediaPipe landmark'ından kanat/yüz genişliği, kanat/kantal arası, burun uzunluğu/yüz yüksekliği, uç orta hat sapmasını hesaplar. Landmark indekslerini TAHMİN ETME: MediaPipe resmi canonical mesh dokümanına bak, indeksleri kodda sabit olarak ve kaynak yorumuyla yaz; emin olmadığın indeksi `TODO(doğrula)` ile işaretle.
   - caliper_mae.py: model ölçümü ↔ kumpas CSV (kişi, alar_mm, uzunluk_mm) → ortalama mutlak hata.
   - repeatability.py, reprojection.py, timing.py (steps_ms loglarından p50/p95).
3. scorecard.py: eval/reports/scorecard.md üretir (aday x metrik tablosu, KARAR sütunu boş şablon).
4. candidates.yaml: mediapipe_baseline, smirk, pixel3dmm, kaolrm, mica, facelift için alanlar: ad, repo, lisans (BİLMİYORSAN "doğrulanmadı"), kurulum_suresi_siniri_dk: 60, durum: bekliyor, notlar.
5. docs/LICENSES.md ve docs/PITCH.md (§4'teki anlatı; sayıların yerine {{ÖLÇÜLECEK}} yer tutucu koy, ASLA uydurma sayı yazma).
6. CLAUDE.md ve AGENTS.md "Sahiplik" bölümüne `eval/ = B + Codex (ölçer, kod değiştirmez)` satırını ekle.

Doğrulama: `pytest eval/tests -q` geçmeli. Yüz fotoğrafı, FLAME dosyası, .pkl/.npz commit etme. Bitince dalı push et, main'e PR aç, ne çalıştırdığını ve çıktısını tek satırda raporla.
```

### 5.2 Codex (denetleyen) — sürekli bağımsız kontrol
```
Sen nose3d reposunun BAĞIMSIZ DENETÇİSİsin. Kod YAZMA (eval/ ve docs/ dışında), düzeltme yapma, sadece ölç ve raporla.
Önce AGENTS.md ve eval/README.md'yi oku. Çalışma dalın: codex/eval.

Her çalıştırmada:
1. `git fetch && git merge origin/main` ve b-texture/a-fitting dallarının son durumuna bak (sadece oku).
2. `pytest -q` (backend/) ve `pytest eval/tests -q`. Başarısız olanları listele.
3. Sunucuyu çalıştır, data/holdout içindeki her kişi için `python eval/scorecard.py` çalıştır (veri yoksa sentetik modda çalıştır ve bunu raporda açıkça belirt).
4. eval/reports/scorecard.md'yi güncelle: her metrik için sayı, önceki çalıştırmaya göre fark (iyileşti / kötüleşti / aynı).
5. candidates.yaml'daki her aday için kapı kriterlerini (kurulum ≤60 dk, lisans, ek süre ≤10 sn, fayda, sözleşme) işaretle. Kurulumu YAPMADAN önce bana sor: ağır bağımlılık (pytorch3d, nvdiffrast, MICA) kurmayı kendiliğinden deneme.
6. Sözleşme ihlali ara: 5023 vertex, birimler, araç kimlikleri (dorsal_width, columella, supratip), api.md ile yanıt alanları, .gitignore'a rağmen commit edilmiş hassas dosya, "model eğittik" ifadesi.

Rapor biçimi (Türkçe, kısa):
- GEÇTİ / KALDI tablosu + kanıt satırı (komut, çıktı).
- En kritik 3 risk.
- Sunumda kullanılabilecek ÖLÇÜLMÜŞ sayılar (yalnızca gerçekten ölçülenler).
- Ölçülemeyen ve neden ölçülemediği (veri yok, kumpas yok, GPU yok vb.).
Uydurma sayı yazma. Emin değilsen "doğrulanmadı" de.
```

### 5.3 Pazarlama metni için (D ya da herhangi biri)
```
docs/PITCH.md ve docs/slides/outline.md dosyalarını oku. Sunum için 5–7 slaytlık iskelet çıkar: problem, çözüm (simülasyon, üretim değil), nasıl çalışır (hangi hazır model ne iş yapar, lisansıyla), kanıt (ölçülmüş sayılar için yer tutucu), açıklanabilir öneri, gizlilik ve hız, dürüst sınırlar ve yol haritası. Rakipleri nesnel anlat. Ölçülmemiş hiçbir doğruluk sayısı yazma; yer tutucuyu bırak. Türkçe, jüri 5 dakika dinleyecek.
```

---

## 6. Sıra (bugün)
1. Claude Code PR'ları (skills, b-texture) birleşsin.
2. Claude Code §5.1 ile `eval/` iskeletini kursun (≈30–40 dk).
3. Codex worktree'de §5.2'yi başlatsın; ilk raporda taban çizgisini alsın.
4. 21:00 v0.1 gelince taban çizgisi sayıları kaydedilsin; adaylar (SMIRK vb.) bundan sonra, 60 dk sınırıyla denensin.
5. D kumpas ölçümlerini ve ≥3 çekim/kişi fotoğraflarını `data/` altında toplasın (repoya girmez).
