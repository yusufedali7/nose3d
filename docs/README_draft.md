# nose3d — README taslağı

> Sahibi: D. Teslimde kökteki `README.md` bununla değiştirilir.
> **Bu araç tıbbi karar yerine geçmez.**

## Ne yapar

## Kurulum

### Backend (Python 3.11)

### GPU (PyTorch cu128)

### Varlıklar (FLAME, MediaPipe)

### Frontend (Node 20+)

### Çalıştırma

## Donanım

## Kullanılan modeller ve lisanslar

| Bileşen | Lisans | Ticari olmayan? |
|---|---|---|
| FLAME 2023 Open | CC-BY-4.0 | Hayır |
| MediaPipe Face Landmarker | Apache 2.0 | Hayır |
| Landmark düzeltmesi (`backend/app/lmk_correction.json`: Ava256'dan 40 ortalama landmark ofseti; `NOSE3D_LMK_CORRECTION=off` ile kapanır) | CC BY-NC 4.0 (RealDenseFace-Ava256) | **Evet — ticari olmayan** |
| Yoğun fit: RealDenseFace ViT-S (`backend/app/dense_fit.py`, ağ kodu `backend/app/rdf/`; ağırlıklar repoda yok; `NOSE3D_DENSE=0` ile kapanır) | Kod ve ağırlıklar MIT; ağırlıklar Ava256 (CC BY-NC 4.0) ile eğitilmiş; omurga DINOv3 (Meta, DINOv3 Lisansı) | **Evet — ticari olmayan** (eğitim verisi) |
| three.js, React, trimesh, FastAPI, OpenCV | MIT / BSD / Apache | Hayır |

## Mimari

### Akış

### API sözleşmesi

### Burun araçları

## Süreler

## Sınırlar

## Gizlilik ve veri
