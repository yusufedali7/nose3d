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
| `app/llm.py` | Gemini / Groq / OpenAI / OpenRouter / Ollama / Anthropic adaptörü |
| `app/prompts.py` | Sistem talimatı (teşhis yok, garanti yok, kaynaksız bilgi yok) |
| `app/guard_out.py` | Cevaptan "garanti", "%100", "risksiz", mg dozu gibi ifadeleri ayıklar |
| `app/model_context.py` | Simülasyondaki araç değerlerini okunur metne çevirir; soruya göre kamerayı ilgili görünüme çevirir |
| `knowledge/tr/` | 23 başlangıç parçası. **Hepsi TASLAK, hekim onayı bekliyor** |
| `tests/` | 20 test (`python -m pytest tests`), API anahtarı gerekmez |

## Bilgi eklemek

`knowledge/README.md`. Yeni `.md` dosyası ekleyin → `POST /kb/reload` veya servisi yeniden başlatın. Yeniden eğitim yok.

## Gizlilik

Asistana fotoğraf gitmez; yalnızca soru metni (kişisel veriler maskelenmiş) ve araç değerleri gider.
Konuşmalar maskelenmiş olarak `logs/chat.jsonl` dosyasına yazılır (git'e girmez).
Yurt dışındaki bir API'ye veri gönderildiğini gerçek hastalarla kullanmadan önce aydınlatma metnine yazın.
**Bu araç tıbbi karar yerine geçmez.**
