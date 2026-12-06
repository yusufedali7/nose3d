# Bilgi tabanı

Her `.md` dosyası bir bilgi parçasıdır. Chatbot yalnızca buradaki bilgilere dayanarak cevap verir.

**Durum: tüm dosyalar TASLAK.** Gerçek hastaya açılmadan önce her dosyayı bir hekim okuyup onaylamalı;
onaylayınca `durum: ONAYLI` ve `onaylayan: Op. Dr. ...` satırlarını doldurun.

## Yeni parça eklemek

1. `tr/` altına yeni bir dosya açın (ad: kısa-tireli-başlık.md).
2. Üst bilgi bloğunu kopyalayın; `anahtar:` satırına kullanıcıların yazacağı kelimeleri ekleyin (aramayı güçlendirir).
3. 300 kelimeyi geçmeyin; tek bir soruya cevap veren bir parça en iyi sonucu verir.
4. Sunucuyu yeniden başlatın ya da `POST /kb/reload` çağırın. Yeniden eğitim yoktur.

```markdown
---
id: ornek-parca
baslik: Kullanıcının sorabileceği soru biçiminde başlık
dil: tr
konu: ameliyat-sonrasi
anahtar: eşanlamlı kelimeler halk ağzı ifadeler
durum: TASLAK - hekim onayı bekliyor
onaylayan:
---
Sade, kısa paragraflar. Kesin süre/doz yerine "hekiminizin takvimi esastır".
```

İnternetten metin kopyalamayın (telif). Hekimin kendi cümleleri veya lisanslı içerik kullanın.
