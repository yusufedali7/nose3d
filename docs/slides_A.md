# Slayt içeriği — A (kafa modeli ve doğruluk)

Kaynak: README "Doğruluk ve yöntem", docs/A_HANDOFF.md. Yüz görüntüsü yok; görseller D'nin seçtiği onaylı örneklerden.

## Slayt 1 — Hangi model hangi adımda, neden

- **Yüz noktaları: MediaPipe Face Landmarker** (Apache 2.0): hızlı (~40 ms/kişi), 478 nokta, ±45°'de de çalışıyor.
- **3B kafa: FLAME 2023 Open** (CC-BY-4.0): sabit 5023 vertex → burun bölgeleri bir kez tanımlanır, araçlar her kişide aynı.
- **Kişiye uyarlama: çok açılı optimizasyon**, eğitim yok: ön + ±45° (+ varsa 90° ve video kareleri) birlikte; ~1.6 s.
- **Bizim eklediğimiz:** `ava256` ön ayarı + landmark düzeltmesi (40 nokta) + kanat +1 mm, hepsi gerçek taramalarla ölçülerek seçildi.
- **Doku: kendi fotoğrafları** (kaş, göz, dudak kişinin kendisi) + görülmeyen bölgeler için ayna/saç/boyun dolgusu.
- **Neden bunlar değil:** Gaussian kafalar (FaceLift, LAM) mesh vermez; genel görüntüden-3B (TRELLIS, Hunyuan3D) ayrıntı uydurur.

## Slayt 2 — Doğruluğu nasıl ölçtük

- **Gerçek 3B taramalar (Ava256, yalnızca değerlendirme):** burun hatası 4.91 (eski ayar, 16 kişi) → 3.81 → **3.45 mm** (36 kişi); yüz 3.62 → **3.36 mm**.
- **Çapraz doğrulama:** her ayar, ayarlanmadığı kişilerde ölçüldü; kötüleşen kişi sayısı da raporlandı (3/36, hiçbiri > 0.3 mm).
- **5 yöntem denendi ve bırakıldı** (kontur, MediaPipe derinliği, profil silueti, üçgenleme, de-shrinkage): hepsi hatayı artırdı.
- **mm/derece doğruluğu:** birim testleri: +2 mm → tepe noktası 2.00 mm (±0.05) hareket eder; genişlik tam değer kadar değişir; açı ±0.1°.
- **Araç sınırları ölçüldü:** her uç değerde kenar gerilmesi < %30, ters üçgen ve öz-kesişim yok (8 kafa).
- **Görsel kontrol:** 8 gönüllü + London Face Set'ten 20 kişi; ön, ±45°, profil, burun yakın plan.

## Jüri soruları — A'nın cevapları

**1. Hangi modeli hangi adımda kullandınız?**
MediaPipe Face Landmarker → yüz noktaları; FLAME 2023 Open → 3B kafa; kendi çok açılı optimizasyonumuz → kişiye uyarlama;
MediaPipe selfie segmenter → doku dolgusunda arka planı ayırma. Doku fotoğraflardan doğrudan izdüşümle; sinir ağı yok.

**2. Neden bu model? Başka ne denediniz?**
FLAME'in sabit topolojisi burun araçlarını her kişide aynı vertex'lere bağlamamızı sağlıyor ve dokulu mesh veriyor.
Burnu fotoğraftan iyileştirmek için 5 yöntem denedik (kontur, MediaPipe derinliği, profil silueti, üçgenleme, de-shrinkage);
hepsi gerçek/sentetik ölçümde hatayı artırdı, bıraktık.

**3. Hazır modelin üzerine ne eklediniz?**
Çok açılı fit (poz + odak + şekil birlikte), gerçek taramalarla seçilmiş ön ayar, 40 noktalık landmark düzeltmesi
(burun 3.81 → 3.45 mm), kanat genişliği düzeltmesi, görülmeyen doku dolgusu, ölçülmüş sınırlarla 12 burun aracı.

**4. Burun ortalama değil, kişinin kendi burnu mu?**
Kısmen. Burun noktalarına 8 kat ağırlık ve zayıf şekil önceli sayesinde uzunluk ve kanat genişliği kişiye göre değişiyor.
Sınır: uç çıkıklığı ve sırt kemeri ortalamaya yakın kalıyor; ölçtük ve açıkça söylüyoruz. Doku her zaman kişinin kendi burnu.

**5. Kaydırıcıdaki mm modelde doğru mu?**
Ölçek iris çapından (~11.7 mm) gelir, mesh metreye çevrilir. Birim testleri: her araç uç değerlerde tepe noktasını tam
değer kadar (±0.05 mm), genişlik araçları toplam genişliği tam değer kadar, açı aracı ±0.1° içinde hareket ettirir;
tarayıcıdaki kod Python referansıyla 0.001 mm içinde aynı. Kumpas karşılaştırması: [D'nin ölçümleri gelince eklenecek].

**6. Nerede yetersiz kaldı? Daha fazla süre olsa?**
Burun ucu çıkıklığı ve kemer (yukarıda). Profil fotoğrafından güvenilir bir siluet terimi ve daha çok gerçek tarama
ile bu iki ölçüyü kişiye özgü yapmayı denerdik. Kulak üstü/arka kafa dokusu tahmine dayalı (dolgu).

**7. En çok süre nerede? Donanım?**
Kişi başına ~6 s (RTX 5060 Ti, CUDA 12.8): doku + dolgu ~3.4 s, fit ~1.6 s, dışa aktarma ~0.3 s. 10 dakika sınırının çok altında.

**8. Lisanslar? Fotoğraflar nasıl korundu?**
FLAME 2023 Open CC-BY-4.0, MediaPipe Apache 2.0; landmark düzeltmesi Ava256'dan türetildiği için CC BY-NC 4.0 —
**ticari olmayan** (`NOSE3D_LMK_CORRECTION=off` ile kapanır). Ücretli/kapalı API yok, işlem kendi bilgisayarımızda;
fotoğraflar ve üretilen kafalar depoya girmez; gönüllüler için onam formu: `docs/consent_form_tr.md`.
