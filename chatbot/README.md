# nose3d chatbot

Burun estetiği bilgilendirme asistanı. Ayrı bir FastAPI servisi (port **8001**); ana uygulamaya `POST /chat` ile bağlanır.
Modeli eğitmiyoruz: soru → bilgi tabanında arama (BM25) → dil modeli kaynaklara dayanarak cevaplar (RAG).

## 5 dakikada çalıştır (Windows)

```bat
cd chatbot
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
REM .env dosyasını açıp LLM_PROVIDER ve anahtarı yazın (aşağıya bakın)
.venv\Scripts\python -m uvicorn app.main:app --port 8001 --reload
```

Ya da kısaca `start_chatbot.bat` dosyasına çift tıklayın.
Test sayfası: http://localhost:8001 · Durum: http://localhost:8001/health

Frontend (`npm run dev`) açıkken sağ alttaki **Asistana sor** düğmesi bu servise bağlanır.
Farklı adres için frontend'de `.env.local` içine `VITE_CHAT_URL=http://<ip>:8001` yazın.

## API anahtarı (ücretsiz seçenekler)

| Sağlayıcı | Nereden | `.env` |
| --- | --- | --- |
| Google Gemini (ücretsiz katman) | https://aistudio.google.com/apikey | `LLM_PROVIDER=gemini` + `GEMINI_API_KEY=...` |
| Groq (ücretsiz, kart gerekmez) | https://console.groq.com/keys | `LLM_PROVIDER=groq` + `GROQ_API_KEY=...` |
| Anthropic Claude (ücretli) | https://console.anthropic.com | `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY=...` |
| Anahtarsız demo | — | `LLM_PROVIDER=mock` |

- Model adı hata verirse (`HTTP 404`) `.env` içinde `LLM_MODEL=` satırına sağlayıcının güncel model adını yazın.
- Kota dolarsa (`HTTP 429`) veya internet giderse servis **çökmez**: cevabı bilgi tabanından derleyip "Demo modu" notuyla döner.
  `/health` ve test sayfasının sağındaki "Son yanıt" kutusu hangi sağlayıcının cevap verdiğini gösterir.
- `.env` git'e girmez. Anahtarı kimseyle paylaşmayın, repoya yazmayın.

## Neler var

| Dosya | Görev |
| --- | --- |
| `app/main.py` | `/chat`, `/health`, `/kb`, `/kb/reload`, test sayfası |
| `app/guard_in.py` | Acil belirti → sabit 112/hekim metni; ilaç/doz ve fiyat → sabit yönlendirme; TC/telefon/e-posta maskeleme |
| `app/kb.py` | `knowledge/tr/*.md` yükleme ve BM25 arama (Türkçe kök kısaltma) |
| `app/llm.py` | Gemini / Groq / OpenAI / OpenRouter / Ollama / Anthropic adaptörü (`complete` + fonksiyon çağrısı için `complete_tools`) |
| `app/prompts.py` | Sistem talimatı (teşhis yok, garanti yok, kaynaksız bilgi yok) |
| `app/guard_out.py` | Cevaptan "garanti", "%100", "risksiz", mg dozu gibi ifadeleri ayıklar |
| `app/model_context.py` | Simülasyondaki araç değerlerini okunur metne çevirir; soruya göre kamerayı ilgili görünüme çevirir |
| `app/edit_agent.py` | Sohbetle düzenleme: Türkçe komut → `set_tool`/`undo`/`reset` aksiyonları (aşağıya bakın) |
| `knowledge/tr/` | 23 başlangıç parçası. **Hepsi TASLAK, hekim onayı bekliyor** |
| `tests/` | 96 test (`python -m pytest tests`); `.env`'de anahtar olsa bile mock ile çalışır (`conftest.py`) |

## Sohbetle düzenleme

Model açıkken panelde komut yazınca simülasyondaki burun araçları değişir. Kaydırıcılar, geri alma ve geçmiş
(changes.json) aynı yoldan (`App.changeTool` / `undoChange` / `resetTools`) güncellenir; her uygulanan değişiklik
sohbette `✓ Burun sırtı kemeri 0 → −2 mm` satırı ve **Geri al** düğmesiyle görünür.

| Örnek komut | Sonuç |
| --- | --- |
| kemeri 2 mm azalt · kemeri 1 mm yükselt · kemeri tamamen al | `dorsal_hump` −2 · +1 · en alt sınır |
| burun ucunu 5 derece kaldır · ucu biraz indir | `tip_rotation` +5 · −3 |
| ucu 2 mm öne çıkar · ucu biraz incelt | `tip_projection` +2 · `tip_width` −1 |
| burnu yarım santim kısalt · burnu 1 santim kısalt | `nose_length` −5 · −6 (sınır, cevapta söylenir) |
| kanat tabanını 1,5 mm daralt · kanatları biraz daralt | `alar_base_width` −1,5 · −1 |
| eğriliği yüzde 50 düzelt | `deviation` %50 |
| kemeri −2 mm yap · kemer −2 olsun · ucu 10 dereceye kaldır | mutlak değer |
| kemeri 2 mm azalt ve ucu 5 derece kaldır | iki değişiklik |
| geri al · hepsini sıfırla · kemeri sıfırla | son değişiklik / hepsi / tek araç |

- Sayılar: `2`, `2,5`, `2.5`, `iki`, `iki buçuk`, `yarım`. Birim: mm / milim · cm / santim (×10) · derece / ° · yüzde / %.
  Birim yoksa aracın birimi kullanılır. "biraz" = 1 mm / 3° / %10.
- **Soru sorar, hiçbir şey değiştirmez:** açı aracına mm ("ucu 3 mm kaldır"), belirsiz miktar ("kemeri çok azalt"),
  miktarsız ("kemeri azalt"), bölge belirsiz ("burnu daralt", "ucu 1 mm azalt"), işaretsiz mutlak değer ilk değişiklikte ("kemeri 3 mm yap").
- **Öneri vermez:** "bana en uygun burnu yap", "burnumu güzelleştir", "ne kadar azaltmalıyım" → hiçbir değer değişmez, hekime yönlendirir.
- Sınırlar koddan değil istekteki `tool_specs`'ten okunur; değer step'e yuvarlanır ve `[min, max]`'a sıkıştırılır.
- Kural tabanlı ayrıştırıcı her zaman önce çalışır (API'siz, ~1 ms). Komut gibi görünüp bölge anlaşılamazsa ve dil modeli
  bağlıysa LLM fonksiyon çağrısı (`set_tools`, `undo`, `reset`, `ask_clarification`) denenir; çıktısı aynı doğrulamadan geçer.
  Cevap metni her zaman sabit şablondur (LLM'e yazdırılmaz).
- Örnek modda (`VITE_USE_MOCK=1`) veya görüntüleyici düzenlemeye hazır değilken değişiklik uygulanmaz, mesajda belirtilir.

## Bilgi eklemek

`knowledge/README.md`. Yeni `.md` dosyası ekleyin → `POST /kb/reload` veya servisi yeniden başlatın. Yeniden eğitim yok.

## Gizlilik

Asistana fotoğraf gitmez; yalnızca soru metni (kişisel veriler maskelenmiş) ve araç değerleri gider.
Konuşmalar maskelenmiş olarak `logs/chat.jsonl` dosyasına yazılır (git'e girmez).
Yurt dışındaki bir API'ye veri gönderildiğini gerçek hastalarla kullanmadan önce aydınlatma metnine yazın.
**Bu araç tıbbi karar yerine geçmez.**
