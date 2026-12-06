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

## 4. Değerlendirme veri setleri (`data/` altına — GIT'E GİRMEZ)

Veri setleri repoya konmaz: gerçek kişilerin yüz fotoğrafları (kişisel veri), lisansları ticari değil
(repo teslimde açılır, haklar Pro Sicht'te) ve git geçmişi kalıcıdır. Repoda yalnızca link + komut durur.

### 4.1 RealDenseFace-Ava256 (İNDİRİLDİ: doğrulama setinden 3 kişi, 239 MB)

- Sayfa: https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256
- Kaynak: Meta Ava-256 — https://github.com/facebookresearch/ava-256
- Lisans: **CC-BY-NC-4.0** (ticari değil; yalnızca değerlendirme, ürüne girmez, README'de beyan edilir)
- İçerik: 256 kişi × 80 kamera, her kare için FLAME 2023 kaydı (gerçek 3D şekil, mm) → burun hatası (mm) ölçümü

Aynı 3 kişiyi indirmek (repo kökünden):

```bash
B=https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/resolve/main
D=data/ava256/raw
mkdir -p $D/Images $D/registrations $D/metadata $D/splits
for f in metadata/cameras.json metadata/images_validation.parquet metadata/frames_validation.parquet splits/validation_subjects.txt; do curl -fL -o $D/$f $B/$f; done
for s in 20230718--1434--YYA788 20230512--1009--ZEL435 20230915--1145--ZEM686; do
  curl -fL -o $D/Images/$s.tar $B/Images/$s.tar
  curl -fL -o $D/registrations/$s.npz $B/registrations/$s.npz
done
backend/.venv/Scripts/python scripts/prepare_ava256.py   # → data/ava256/subjects/<kişi>/{front,right45,left45,...}.jpg + gt.npz
```

| Dosya | Boyut |
|---|---|
| [Images/20230718--1434--YYA788.tar](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/blob/main/Images/20230718--1434--YYA788.tar) | 59 MB |
| [Images/20230512--1009--ZEL435.tar](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/blob/main/Images/20230512--1009--ZEL435.tar) | 80 MB |
| [Images/20230915--1145--ZEM686.tar](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/blob/main/Images/20230915--1145--ZEM686.tar) | 84 MB |
| [registrations/](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/tree/main/registrations) (aynı 3 ad, `.npz`) | 3 × 6 MB |
| [metadata/cameras.json](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/blob/main/metadata/cameras.json) | 8 MB |
| [metadata/images_validation.parquet](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/blob/main/metadata/images_validation.parquet), [frames_validation.parquet](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/blob/main/metadata/frames_validation.parquet) | 2 MB |
| [splits/validation_subjects.txt](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/blob/main/splits/validation_subjects.txt) | <1 KB |

### 4.2 İncelenen, İNDİRİLMEYEN adaylar (5 Ara 2026)

| Ad | Link | İçerik | Lisans (kartta yazan) |
|---|---|---|---|
| Ava256-FLAME-GNM | https://huggingface.co/datasets/myned-ai/Ava256-FLAME-GNM | Ava-256 FLAME + GNM mesh'leri, kameralar (fotoğraf yok) | CC-BY-NC-4.0 |
| CelebAMask-HQ | https://huggingface.co/datasets/harpreetsahota/celebamask-hq | 30K yüz, piksel maskesi (burun sınıfı dahil) | kartta yok; orijinali ticari olmayan araştırma |
| LaPa | https://huggingface.co/datasets/kiyoonkim/LaPa | 22K yüz, 11 sınıf maske (burun dahil) + 106 nokta | ticari olmayan |
| Biwi Kinect Head Pose | https://huggingface.co/datasets/ETHZurich/biwi_kinect_head_pose | 20 kişi, RGB-D, baş açısı etiketli | ticari olmayan araştırma/eğitim |
| DAD-3DHeads | https://huggingface.co/datasets/t-martyniuk/DAD-3DHeadsDataset | tek fotoğraf + 3D baş etiketi | CC-BY-NC-SA-4.0, kurumsal e-postayla başvuru |
| rhinoplasty_lora | https://huggingface.co/datasets/morlako/rhinoplasty_lora | 127 ameliyat öncesi/sonrası çift (Stable Diffusion LoRA için) | CC-BY-NC-4.0 |

Hazır (eğitilmiş) burun bölütleme modelleri — eğitim yapmadan burun maskesi verir:

| Model | Link | Not |
|---|---|---|
| face-parsing (SegFormer, CelebAMask-HQ) | https://huggingface.co/jonathandinu/face-parsing | etiket 2 = burun; lisans SegFormer kodu + CelebAMask-HQ ile uyumlu → ticari değil |
| BiSeNet face parsing (LiteRT) | https://huggingface.co/litert-community/BiSeNet-Face-Parsing-LiteRT | kart MIT; ağırlıklar CelebAMask-HQ ile eğitilmiş → veri lisansı ticari değil |

## RealDenseFace (isteğe bağlı yoğun fit, NOSE3D_DENSE=1)
Hazır model (MIT kod+ağırlık, eğitim yok). Dosyalar `backend/assets/rdf/` altına (git'e girmez):

```
mkdir -p backend/assets/rdf
curl -L -o backend/assets/rdf/vits.pth         https://huggingface.co/LinzhouLi/RealDenseFace/resolve/main/weights/realdenseface/vits.pth
curl -L -o backend/assets/rdf/flame_assets.npz https://huggingface.co/LinzhouLi/RealDenseFace/resolve/main/weights/flame/flame_assets.npz
pip install timm
```
sha256: vits.pth `9644fb9c…99ea15c`, flame_assets.npz `922cb76f…51589151dd3` (HF `checksums.sha256`).
Lisans notu: ağırlıklar Ava-256 (CC BY-NC) ile eğitilmiş ve DINOv3 omurgası içerir; kullanım kararı takımda.
