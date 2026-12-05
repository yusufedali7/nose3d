# nose3d — ajan kuralları
Amaç: 3 fotoğraftan (ön, sağ 45°, sol 45°) dokulu, kişiye benzeyen FLAME kafa + tarayıcıda burun araçları (mm/derece) + önce/sonra karşılaştırma. Plan: docs/HACKATHON_PLAN.md
Kod dondurma: 6 Aralık 12:30. Gizli test setinde 1. kişi ≤10 dk'da model üretmezse takım 0 alır.
Sözleşmeler: contracts/ altındadır (api.md, nose_regions.schema.json, changes.schema.json); formatı sadece takım kararıyla değiştir. Araç kimlikleri ve alan adları şemadaki gibidir (ör. dorsal_width, columella, supratip; fotoğraf alanları front, right45, left45, right90, left90, video).

## Sahiplik
backend/app/{landmarks,flame_model,fit,nose_refine}.py = A; {main,scale,texture,export}.py + scripts/ = B; frontend/{viewer,tools,compare,export} = C; frontend/upload, backend/app/{check,video}.py, docs/ = D. nose_regions.py = C + A. Başkasının dosyasını değiştirmeden önce sor.

## Donanım ve erişim
- GPU: Ömer'in masaüstü, RTX 5060 Ti, AnyDesk (oturum ~5 dk'da düşer). RTX 50 = Blackwell → CUDA 12.8, PyTorch cu128. Eski CUDA sürümü kurma.
- İş akışı: laptopta yaz → GitHub'a push → masaüstünde `git pull` + sunucuyu yeniden başlat. Sunucular masaüstünde kendi terminallerinde çalışır.
- Bir laptopta CPU ile çalışan yedek backend bulunur (yavaş ama <10 dk).

## Kurallar
- Birimler metre (UI ve JSON'da mm/deg). 1 mm = 0.001. Y yukarı, Z öne (kameraya doğru), +X = kişinin solu. Orijin = gözlerin ortası.
- Mesh: FLAME 2023 Open, 5023 vertex, vertex sırası asla değişmez. Burun bölgeleri vertex indeksiyle bir kez tanımlanır.
- Her işlem hattı adımı süresini ms olarak loglar (steps_ms).
- Eğitim yok: önceden eğitilmiş modeller + kişi başına optimizasyon. "Model eğittik" / "transfer learning" deme.
- Kullanma: Gaussian-splat kafalar (FaceLift, LAM), genel image-to-3D (TRELLIS, Hunyuan3D, TripoSR), ücretli/kapalı API'ler (Higgsfield vb.), FLAME'in istatistiksel albedo dokusu.
- ASLA commit etme: backend/assets/, backend/outputs/, data/, *.pkl, *.npz, *.npy, *.pt, *.task, .env, yüz fotoğrafları, gönüllülerin üretilmiş kafaları, FLAME model dosyaları.
- Her değişiklikten sonra çalıştırarak doğrula; FLAME/MICA dosya yollarını tahmin etme, assets/ içine bak.

## Git
- Küçük commit, kendi dalında çalış (a-fitting, b-texture, c-viewer, d-delivery), main'e PR ile; main her zaman çalışır. Backend PR'larını A, frontend PR'larını C birleştirir.
- Etiketler: v0.1 (kaba uçtan uca), v0.2 (benzerlik), v0.3 (hız/kararlılık), v1.0 (12:30 dondurma). Son etiketli sürümü bozma; 45 dk'dan uzun süren engeli bırak veya basitleştir.

## Arayüz
Türkçe, sade, büyük kontroller. "Öncesi" / "Sonrası" etiketleri her zaman görünür. Alt bilgi: "Bu araç tıbbi karar yerine geçmez."

## Skill'ler
.claude/skills/: face-reconstruction (backend), nose-tools (burun araçları), viewer-compare (frontend), hackathon-delivery (zaman çizelgesi, teslim). Codex dahil tüm ajanlar: işe başlamadan ilgili .claude/skills/*/SKILL.md dosyasını oku.

## Devir ve denetim
Devir: docs/CODEX_HANDOFF.md (durum ve yapılacaklar), docs/EVAL_PITCH_PLAN.md (denetim ve pazarlama). Her yeni oturumda önce bunları oku.
