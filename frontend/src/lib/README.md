# frontend/src/lib/

Sahibi: **A** (C'nin kullanımı için). React/three içermeyen saf yardımcılar.

## `noseTools.ts` — burun araçları deformasyonu

Backend'deki `backend/app/nose_regions.py` `apply_tools` ile birebir aynıdır. `noseTools.test.ts` bunu altın
veriyle doğrular (tolerans 1e-6 m). Altın veriyi yenilemek için: `python backend/tools/export_nose_golden.py`.

```bash
npm test          # vitest run
```

### Kaydırıcıdan çağırma

```ts
import * as THREE from 'three';
import { applyToolsInto, buildChangesJson, clampEdit, seamMapFromPositions, type Edits, type NoseRegions } from '../lib/noseTools';

// Model yüklenince BİR KEZ:
const regions: NoseRegions = await (await fetch(API + resp.nose_regions_url)).json();
const geom = (gltf.scene.getObjectByProperty('isMesh', true) as THREE.Mesh).geometry as THREE.BufferGeometry;
const pos = geom.attributes.position as THREE.BufferAttribute;
const base = (pos.array as Float32Array).slice();      // değişmeyen kopya (reset = base'e dön)
const dupOf = seamMapFromPositions(base);              // UV dikiş kopyaları (head_seams.json gerekmez)
const edits: Edits = {};

// Her kaydırıcı hareketinde:
function onSlider(toolId: string, value: number) {
  const tool = regions.tools.find((t) => t.id === toolId)!;
  edits[toolId] = clampEdit(tool, value);
  applyToolsInto(pos.array as Float32Array, base, regions, edits, dupOf); // yerinde, yeni dizi yok
  pos.needsUpdate = true;
  geom.computeVertexNormals();
  geom.computeBoundingSphere();
}

// Dışa aktarma (contracts/changes.schema.json + Türkçe etiketli `edits` listesi):
const json = buildChangesJson(resp.model_id, regions, edits, history);
```

- **Sıra bağımsız:** her araç `base` üzerinden hesaplanır; undo = `edits`'i önceki duruma al + `applyToolsInto`,
  reset = `edits = {}` (ya da `pos.array.set(base)`).
- **Birimler:** `mm` / `deg` / `%` — değer aracın biriminde; `tool.min..max` aralığı sözleşmede.
- **Genişlik araçları** (`tip_width`, `alar_base_width`, `dorsal_width`, `alar_flare`): değer TOPLAM genişlik
  değişimidir (her yan değerin yarısı kadar).
- **`tip_rotation`:** `direction.pivot_vertex` (subnasale) etrafında; + değer uç yukarı.
- **`deviation` (%):** `direction.offsets_m`; 100 % = burun orta hattı X = 0'a.
- **Dikiş kopyaları:** GLB'de vertex `i < 5023` FLAME vertex `i`; sonrakiler UV dikiş kopyalarıdır.
  `seamMapFromPositions` bunları aynı konumdaki kaynağa bağlar (örnek kafa için `head_seams.json`'daki
  `duplicate_of` de verilebilir). Burun bölgelerinde şu an dikiş vertex'i yok; harita yine de güvence.
- UV'ler değişmez → doku vertex'lerle birlikte hareket eder.
