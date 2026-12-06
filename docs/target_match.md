# Hedefe benzet: ölçüm noktaları ve doğrulama

Kod: `backend/app/nose_metrics.py` (ölçümler), `backend/app/target.py` (çözücü), `POST /target` (`backend/app/main.py`),
`frontend/src/target/TargetPanel.tsx`. Doğrulama aracı: `backend/tools/target_debug.py` (çıktılar `data/debug_target/`, git'e girmez).

## Durum

| Mod | Durum | Neden |
|---|---|---|
| Referans aralıkları (3D, fotoğrafsız) | **Açık** | Yalnızca modelin kendi mesh'i ölçülür. |
| Örnek fotoğraf | **Kapalı** (`NOSE3D_TARGET_PHOTO=1` / `VITE_TARGET_PHOTO=1` ile geliştirmede açılır) | MediaPipe 90° profilde yüz bulamıyor; 45° ne profil (≥60°) ne ön (≤12°). Profil ölçümleri fotoğraftan alınamıyor. |

Referans aralıkları (`backend/app/aesthetic_references.json`) hâlâ **TASLAK – hekim onayı bekliyor**.

## FLAME yüz referans noktaları (`nose_anchors.json` → `face_anchors`)

Ortalama FLAME 2023 Open kafası, orijin gözlerin ortası, metre; +X kişinin solu, Y yukarı, Z öne.

| Nokta | Vertex | Nasıl bulundu | Konum (mm) |
|---|---|---|---|
| endocanthion_l | 1369 | MediaPipe 362 → FLAME gömmesi (`mediapipe_landmark_embedding.npz`), barycentric ağırlığı en büyük vertex | x > 0 |
| endocanthion_r | 2518 | MediaPipe 133 → gömme, aynı yöntem | x < 0 |
| labrale_superius | 3541 | MediaPipe 0 → gömme, aynı yöntem | (0,05; −59,3; 35,0) |
| glabella | 3572 | **Geometrik kural** (gömmede yok) | (0,5; 11,4; 25,3); nasion'un 9,2 mm üstü |
| menton | 3414 | **Geometrik kural** (gömmede yok) | (−0,7; −115,2; 17,8); nasion'un 117,3 mm altı |

Görsel doğrulama: endocanthion ve labrale_superius FLAME'de önden ve profilden, MediaPipe noktaları
(glabella, nasion, endocanthion, subnasale, labrale_superius, menton) fotoğrafta kontrol edildi (6 Aralık 2026).
glabella ve menton çizimleri (`flame_front.png`, `flame_profile.png`) kontrol bekliyor.

### Geometrik kural (`target_debug.geometric_face_anchors`)

Orta hat adayları: önce `nose_anchors.json` "midline" vertex'leri; koşulu sağlayan yoksa |x| < 2 mm olan tüm vertex'ler.
"midline" yalnızca burnu kapsıyor (y −45…+2 mm), bu yüzden iki nokta da |x| < 2 mm yedeğiyle bulundu.

- **glabella:** orta hatta, nasion'un 8–25 mm yukarısındaki bantta en önde (max z) vertex.
- **menton:** orta hatta, ağız altında (y < labrale_superius), FLAME `face` maskesinde (`FLAME_masks.pkl`) en alt (min y) vertex.
  Maske şartı istenen kurala EK: FLAME boyun içerir ve çene profili boyuna kesintisiz iner; maskesiz en alt orta hat
  noktası boyun tabanı olur (vertex 3284, y −200 mm). Maskeyle nasion–menton = 117 mm.

Yeniden üretmek (backend/ klasöründen): `python -m tools.target_debug [--photos <klasör>] [--write]`.

## Gerçek FLAME kafasında geri kazanım (`test_recovery_flame`)

Gerçek değerler dorsal_hump −2 mm, tip_rotation +6°, alar_base_width −1,5 mm uygulanıp ölçülür; çözücü ölçümlerden
araçları geri bulur.

| Serbest araç | dorsal_hump hata | tip_rotation hata | alar_base_width hata | Süre |
|---|---|---|---|---|
| Yalnızca bu 3 araç | 0,0 mm | 0,0° | 0,1 mm | 9 ms |
| 12 araç | 1,5 mm | 1,0° | 1,5 mm | 44 ms |

12 araçta 8 ölçüm vardır: çözüm tek değildir, ölçümler hedefe ulaşır (residual 0,018) ama araçlar birebir dönmez.
`alar_base_width` ölçümün kullandığı alare vertex'lerini az hareket ettirir (ağırlık ≈ 0,05; alar_base 0,5).

## Çözücü notları

- Başlangıç bir aracın sınırındaysa (ör. deviation = 0 = min) scipy `trf` ilk adımda duruyordu; başlangıç sınırın
  1e-6·aralık içine alınır.
- Referans modunda hedef aralığın biraz içidir (pay = tolerans: 1° / 0,01, en fazla aralığın %25'i). Tüm ölçümler
  asıl aralıktaysa hiçbir araç değişmez; uygulanmış sonuçla ikinci hesap da değişiklik önermez.
- Ortalama FLAME: nazofrontal 152°, nazolabial 114°, Goode 0,68 (referans aralıklarının dışında).
