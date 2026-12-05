import sys
from pathlib import Path

# `pytest backend/tests` repo kökünden çalışsın diye backend/ import yoluna eklenir.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Ortak test yardımcıları (synthetic.py) için.
sys.path.insert(0, str(Path(__file__).resolve().parent))
