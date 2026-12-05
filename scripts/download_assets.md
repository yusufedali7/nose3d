# Varlıkları elle indirme

Bu dosyalar **git'e girmez** (`.gitignore`: `backend/assets/`, `*.pkl`, `*.npz`, `*.npy`, `*.task`). Desktop'ta (RTX 5060 Ti) ve CPU yedeği laptopta bir kez indirilir.

## 1. FLAME 2023 Open (CC-BY-4.0)

1. https://flame.is.tue.mpg.de adresinde ücretsiz hesap aç, lisansı kabul et.
2. Downloads sayfasından indir:
   - **FLAME 2023 Open** (model dosyası)
   - **FLAME masks** (burun maskesi dahil vertex maskeleri)
   - **FLAME texture space / UV şablonu** (yalnızca UV koordinatları; istatistiksel doku verisi CC BY-NC-SA → **kullanmıyoruz**)
3. Arşivleri açıp içeriği şuraya koy:

```
backend/assets/flame/
```

Dosya adlarını değiştirme; kod yolları tahmin etmez, `backend/assets/flame/` içine bakar. Klasöre konan dosya adlarını takım kanalına yaz.

## 2. MediaPipe Face Landmarker (Apache 2.0)

https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

```
backend/assets/mediapipe/face_landmarker.task
```

## 3. MediaPipe → FLAME landmark embedding

Kaynak adayı: SMIRK (https://github.com/georgeretsi/smirk) veya metrical-tracker. İlk saatte A debug overlay ile doğrular. Konum: `backend/assets/flame/` (dosya adı A tarafından belirlenecek).

## Kontrol

```bash
ls backend/assets/flame backend/assets/mediapipe
git status --ignored backend/assets   # "Ignored files" altında görünmeli
```
