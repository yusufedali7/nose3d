# Hedefe benzet: ölçüm noktaları ve doğrulama

Kod: `backend/app/nose_metrics.py` (ölçümler), `backend/app/target.py` (çözücü), `POST /target` (`backend/app/main.py`),
`frontend/src/target/TargetPanel.tsx`. Doğrulama aracı: `backend/tools/target_debug.py` (çıktılar `data/debug_target/`, git'e girmez).

## Durum

| Mod | Durum | Neden |
|---|---|---|
| Referans aralıkları (3D, fotoğrafsız) | **Açık** (doktor rolü, "literatür aralıkları kalibre edilmedi" uyarısı) | Yalnızca modelin kendi mesh'i ölçülür. |
| Örnek fotoğraf | **Açık** (doktor rolü, Deneysel; `NOSE3D_TARGET_PHOTO=0` / `VITE_TARGET_PHOTO=0` kapatır) | Hedef ön + sağ/sol 45° (+ isteğe bağlı profiller) `/reconstruct` ile aynı fit + ölçekten geçer (`main._target_mesh`, diske yazmaz); ölçümler iki mesh'ten `from_mesh` ile alınır. Tek fotoğraftan MediaPipe ölçümü bu modda kullanılmaz. |
| Vakadan seç | **TODO** | `public/cases.json`'da vaka başına model yolu yok. |

Hasta rolünde düğme yoktur; sohbet "Bu özellik hekiminizle birlikte kullanılır." der. "Uygula" onay penceresi ister.

### Örnek fotoğraf sağlamaları (6 Aralık 2026)

- Kendine benzetme (london_001 modeli, hedef = aynı 5 fotoğraf, gerçek API): hiçbir araç değişmedi; 8 ölçümün farkı 0.
  İstek 1,4–1,8 s (CPU, yoğun fit yok: `timm` kurulu değil).
- A→B (A = ortalama FLAME, B = sabit tohumlu farklı FLAME kimliği; ikinci gerçek kişi fotoğrafı yok): hedeflenen 7 ölçümde
  toplam fark ≈ önce 3,58 → sonra 0,02 (nazolabial 3,45° → 0,01°, Goode 0,050 → 0,000, uzunluk 0,038 → 0,000);
  nazofrontal A'da güvenilmez → hedef dışı. 7 araç değişti, hiçbiri sınırda değil (test_photo_mode_a_to_b_moves_toward_b).
- B → ortalama kafa: 8 araç değişti, sınırda araç yok (test_photo_mode_mean_head_as_target_is_reasonable).

Referans aralıkları (`backend/app/aesthetic_references.json`) hâlâ **TASLAK – hekim onayı bekliyor**.

## FLAME yüz referans noktaları (`nose_anchors.json` → `face_anchors`)

Ortalama FLAME 2023 Open kafası, orijin gözlerin ortası, metre; +X kişinin solu, Y yukarı, Z öne.

| Nokta | Vertex | Nasıl bulundu | Konum (mm) |
|---|---|---|---|
| endocanthion_l | 1369 | MediaPipe 362 → FLAME gömmesi (`mediapipe_landmark_embedding.npz`), barycentric ağırlığı en büyük vertex | x > 0 |
| endocanthion_r | 2518 | MediaPipe 133 → gömme, aynı yöntem | x < 0 |
| labrale_superius | 3541 | MediaPipe 0 → gömme, aynı yöntem | (0,05; −59,3; 35,0) |
| glabella | 3572 | **Geometrik kural** (gömmede yok); yalnızca ÖN düzlem (sapma orta hattı) | (0,5; 11,4; 25,3); nasion'un 9,2 mm üstü |
| menton | 3414 | **Geometrik kural** (gömmede yok) | (−0,7; −115,2; 17,8); nasion'un 117,3 mm altı |

Görsel doğrulama: endocanthion ve labrale_superius FLAME'de önden ve profilden, MediaPipe noktaları
(glabella, nasion, endocanthion, subnasale, labrale_superius, menton) fotoğrafta kontrol edildi (6 Aralık 2026).
menton doğrulandı. face_anchors glabella önden doğru, profilde nasion'un gerisinde: profil ölçümleri artık onu
kullanmaz, profil glabellasını dinamik bulur (aşağıda).

### Geometrik kural (`target_debug.geometric_face_anchors`)

Orta hat adayları: önce `nose_anchors.json` "midline" vertex'leri; koşulu sağlayan yoksa |x| < 2 mm olan tüm vertex'ler.
"midline" yalnızca burnu kapsıyor (y −45…+2 mm), bu yüzden iki nokta da |x| < 2 mm yedeğiyle bulundu.

- **glabella:** orta hatta, nasion'un 8–25 mm yukarısındaki bantta en önde (max z) vertex.
- **menton:** orta hatta, ağız altında (y < labrale_superius), FLAME `face` maskesinde (`FLAME_masks.pkl`) en alt (min y) vertex.
  Maske şartı istenen kurala EK: FLAME boyun içerir ve çene profili boyuna kesintisiz iner; maskesiz en alt orta hat
  noktası boyun tabanı olur (vertex 3284, y −200 mm). Maskeyle nasion–menton = 117 mm.

Yeniden üretmek (backend/ klasöründen): `python -m tools.target_debug [--photos <klasör>] [--write]`.

## Profil (sagital) ölçüm tanımları

Profil ölçümleri orta hatta izdüşümle (z, y) hesaplanır. `nose_anchors.json` → `profile_midline`: ortalama kafada
|x| < 2 mm, z > 0, y −50…+80 mm vertex'leri (topoloji; her FLAME kafasında aynı vertex'ler).

- **Yumuşak doku nasion'u (dinamik):** rhinion'un 0–50 mm yukarısındaki profil penceresinde, rhinion'dan pencerenin
  tepesine çekilen kirişin en gerisinde kalan nokta (en derin / en içbükey). Araç anchor'ı (3553) kullanılmaz.
  Not: ortalama FLAME profilinde rhinion'dan alına z hiç artmıyor (38 → 25 → 16 mm), yani mutlak "en geri" nokta
  pencerenin tepesi olurdu; bu yüzden derinlik kirişe göre ölçülür.
- **Profil glabellası (dinamik):** nasion'un 5–30 mm yukarısında alın profilinin en öndeki (max z) noktası. Bu bantta
  nasion'dan önde nokta yoksa nazofrontal **güvenilmez**: hedefe katılmaz, uyarı yazılır.
- **Nazofrontal:** glabella–nasion doğrusu ile nasion→rhinion (sırt teğeti) arasındaki açı.
- **Nazolabial:** kolumella teğeti (subnasale→kolumella) ile subnasale→labrale superius arasındaki açı.
- **Goode:** projeksiyon = pronasale'nin nasion–alar kıvrım doğrusuna dik uzaklığı (Goode yönteminde yüz dikeyine
  göre "yatay" çıkıklık; Öklid |alar kıvrım→uç| değil), uzunluk = |nasion→pronasale|.

Fotoğraf modunda (kapalı) nasion/glabella MediaPipe noktalarından gelir; dinamik profil yalnızca 3D mesh içindir.

### Ortalama FLAME doğrulaması (ölçüt: aralığın içi ya da ±5° / ±0,03 yakını)

| Ölçüm | Ortalama FLAME | Kadın aralığı | Erkek aralığı | Karar |
|---|---|---|---|---|
| Nazofrontal | 155,8° (güvenilmez) | 115–130° | 115–130° | **Hedef dışı.** Profil glabellası (nasion'un 5,9 mm üstü) nasion'dan 1,2 mm geride; ortalama kafada alın çıkıntısı yok. |
| Nazolabial | 114,4° | 95–110° (+4,4°, ölçüt içinde) | 90–95° (+19,4°) | Kadın: **hedef**. Erkek: **hedef dışı** (ortalama kafa cinsiyete özgü değil). |
| Goode | 0,664 | 0,55–0,60 (+0,064) | aynı | **Hedef dışı.** Olası neden: alar kıvrım anchor'ı (2058/3093) yüz–kanat oluğuna göre doğrulanmadı; 1,3 mm ≈ 0,03. |

Hedef dışı ölçümler `aesthetic_references.json` içinde `"hedef": false` ve `"hedef_disi_neden"` ile işaretli; ekranda
"bilgi" satırı olarak görünür, araç değiştirmez. Bir modelde güvenilmez ölçülen ölçüm o istekte de hedef dışıdır.

Ortalama kafada "Referans aralıklarına getir": Kadın → yalnızca tip_rotation −6° (nazolabial 114,4° → aralık içi);
Erkek → hiçbir araç değişmez (hedefe katılan ölçüm yok).

## Gerçek FLAME kafasında geri kazanım (`test_recovery_flame`)

Gerçek değerler dorsal_hump −2 mm, tip_rotation +6°, alar_base_width −1,5 mm uygulanıp ölçülür; çözücü ölçümlerden
araçları geri bulur.

| Serbest araç | dorsal_hump hata | tip_rotation hata | alar_base_width hata | Süre |
|---|---|---|---|---|
| Yalnızca bu 3 araç | 0,0 mm | 0,0° | 0,1 mm | 9 ms |
| 12 araç | 0,0 mm | 0,0° | 1,5 mm | 65 ms |

Taban kafada güvenilmez ölçümler (ortalama FLAME'de nazofrontal) üründe olduğu gibi hedefe katılmaz. 12 araçta çözüm
tek değildir; ölçümler hedefe ulaşır (residual 0,032) ama araçlar birebir dönmeyebilir.
`alar_base_width` ölçümün kullandığı alare vertex'lerini az hareket ettirir (ağırlık ≈ 0,05; alar_base 0,5).

## Çözücü notları

- Başlangıç bir aracın sınırındaysa (ör. deviation = 0 = min) scipy `trf` ilk adımda duruyordu; başlangıç sınırın
  1e-6·aralık içine alınır.
- Referans modunda hedef aralığın biraz içidir (pay = tolerans: 1° / 0,01, en fazla aralığın %25'i). Tüm ölçümler
  asıl aralıktaysa hiçbir araç değişmez; uygulanmış sonuçla ikinci hesap da değişiklik önermez.
- Budama: aralığının %5'inden az değişen araçlar mevcut değerinde sabitlenip kalanlarla yeniden çözülür (en az araç).
