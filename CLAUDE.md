# nose3d — ajan kuralları
Amaç: 3 fotoğraftan dokulu, kişiye benzeyen FLAME kafa + tarayıcıda burun araçları. Plan: docs/HACKATHON_PLAN.md
Sözleşmeler: contracts/ altındadır; formatı sadece takım kararıyla değiştir.
Klasör sahipliği: backend/app/{landmarks,flame_model,fit,nose_refine}.py = A; {main,scale,texture,export}.py + scripts/ = B; frontend/{viewer,tools,compare,export} = C; frontend/upload, backend/app/{check,video}.py, docs/ = D. Başkasının dosyasını değiştirmeden önce sor.
Birimler metre, Y yukarı, Z öne, FLAME vertex sırası (5023).
ASLA commit etme: backend/assets/, backend/outputs/, data/, *.pkl, *.npz, *.npy, *.pt, *.task, .env, yüz fotoğrafları.
Her değişiklikten sonra çalıştırarak doğrula; FLAME/MICA dosya yollarını tahmin etme, assets/ içine bak.
Küçük commit, kendi dalında çalış (a-fitting, b-texture, c-viewer, d-delivery), main'e PR ile.
Arayüz metinleri Türkçe; alt bilgi: "Bu araç tıbbi karar yerine geçmez."
"Model eğittik" deme: önceden eğitilmiş modeller + kişi başına optimizasyon.
