"""Testler API anahtarı olmadan ve gerçek dil modeline gitmeden çalışır.

.env'de bir sağlayıcı anahtarı olsa bile (load_dotenv var olan ortam değişkenini ezmez) mock kullanılır.
LLM yolunu test eden testler sahte httpx yanıtıyla kendi Settings'lerini kurar.
"""
import os

os.environ["LLM_PROVIDER"] = "mock"
