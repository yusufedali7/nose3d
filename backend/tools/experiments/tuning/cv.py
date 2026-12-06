"""5 katlı CV: yapılandırma eğitim katlarında burun hatasıyla seçilir, dışarıdaki katta ölçülür. Kanat aleveli ayrı tablo."""
import json
from pathlib import Path

import numpy as np

R = json.loads(Path("C:/nose3d/debug/experiments/tune_results.json").read_text())
CUR = "prior=0.0001,comp=300,nose=3,eyemouth=2"
subs = sorted(next(iter(R.values())))
folds = [subs[i::5] for i in range(5)]
nose = lambda k, ss: np.mean([R[k][s]["nose"] for s in ss])  # noqa: E731

held = {}
print("kat | seçilen yapılandırma (eğitim katları) | eğitim burun | dışarıdaki kat: seçilen / mevcut")
for i, f in enumerate(folds):
    train = [s for s in subs if s not in f]
    best = min(R, key=lambda k: nose(k, train))
    for s in f:
        held[s] = best
    print(f"{i} | {best} | {nose(best, train):.3f} | {nose(best, f):.3f} / {nose(CUR, f):.3f}")
cv = {s: R[held[s]][s] for s in subs}
cur = {s: R[CUR][s] for s in subs}
print(f"\nCV burun hatası: seçilen {np.mean([cv[s]['nose'] for s in subs]):.3f} mm vs mevcut {np.mean([cur[s]['nose'] for s in subs]):.3f} mm")
worse = [s for s in subs if cv[s]["nose"] - cur[s]["nose"] > 0.3]
print(f"> 0.3 mm kötüleşen: {len(worse)}/16 {[w[-6:] for w in worse]}")
print(f"CV kanat |hata|: seçilen {np.mean([abs(cv[s]['alar']) for s in subs]):.2f} vs mevcut {np.mean([abs(cur[s]['alar']) for s in subs]):.2f}")
print("\ndenek | mevcut burun | CV burun | fark | mevcut kanat | CV kanat | CV uzunluk | CV çıkık")
for s in subs:
    print(f"{s[-6:]} | {cur[s]['nose']:.2f} | {cv[s]['nose']:.2f} | {cv[s]['nose'] - cur[s]['nose']:+.2f} | "
          f"{cur[s]['alar']:+.1f} | {cv[s]['alar']:+.1f} | {cv[s]['length']:+.1f} | {cv[s]['tip']:+.1f}")
# sabit seçilmiş tek yapılandırma (tüm 16'da en iyi) — gönderilecek aday
allbest = min(R, key=lambda k: nose(k, subs))
print(f"\n16'nın tümünde en iyi: {allbest} → {nose(allbest, subs):.3f}; katlarda seçilenler: {sorted(set(held.values()))}")

# kanat aleveli: genişlik etkisi doğrusal (+v mm), CV'de ölçülen yapılandırmanın üstüne
print("\nalar_flare v | CV kanat |hata| | kötüleşen (|hata| artan) | imzalı ort")
for v in (0, 0.5, 1.0, 1.5, 2.0):
    a = np.array([cv[s]["alar"] + v for s in subs])
    b = np.array([cv[s]["alar"] for s in subs])
    print(f"{v:.1f} | {np.abs(a).mean():.2f} | {(np.abs(a) > np.abs(b) + 1e-9).sum()}/16 | {a.mean():+.2f}")
