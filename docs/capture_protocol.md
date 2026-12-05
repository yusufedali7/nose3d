# Fotoğraf ve video çekim rehberi

Çekimi iyi ışık alan, sade bir yerde yapın. Gönüllü kameradan yaklaşık 1 m uzakta dursun. Telefon göz hizasında ve sabit olsun. Işık yüze eşit ve yumuşak gelsin; arkadan sert ışık olmasın. İfade nötr olsun. Saç ve gözlük yüzü, gözleri veya burun kenarlarını kapatmasın.

## Fotoğraflar

Her karede baş dik, gözler açık ve yüz kadrajın ortasında olsun. Telefonu değil, başınızı çevirin.

1. **Ön:** Kameraya doğrudan bakın.
2. **Sağ 45° (`right45`):** Gönüllü kendi sağına yaklaşık 45° dönsün.
3. **Sol 45° (`left45`):** Gönüllü kendi soluna yaklaşık 45° dönsün.
4. **Sağ 90° (`right90`, isteğe bağlı):** Gönüllü kendi sağına dönüp profilden görünsün.
5. **Sol 90° (`left90`, isteğe bağlı):** Gönüllü kendi soluna dönüp profilden görünsün.

Sağ ve sol, kameraya göre değil gönüllünün kendi yönüne göredir.

## Video

İsteğe bağlı 5–10 saniyelik videoda telefon sabit kalsın. Gönüllü başını önden başlayarak yavaşça kendi sağına, sonra kendi soluna çevirsin. Işık ve mesafe çekim boyunca değişmesin.

## Dosya adları

Dosyaları `data/raw/kisiXX/` altında, API alan adlarıyla aynı olacak şekilde adlandırın:

```text
data/raw/kisiXX/front.jpg
data/raw/kisiXX/right45.jpg
data/raw/kisiXX/left45.jpg
data/raw/kisiXX/right90.jpg
data/raw/kisiXX/left90.jpg
data/raw/kisiXX/video.mp4
```

`right90`, `left90` ve `video.mp4` isteğe bağlıdır. Fotoğraf alanları için `.jpg` yerine `.png` de kullanılabilir.
