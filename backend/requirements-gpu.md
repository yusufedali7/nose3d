# GPU kurulumu (PyTorch cu128, RTX 5060 Ti)

`requirements.txt` torch içermez; GPU sürümü CUDA 12.8 index'inden ayrıca kurulur.

Ön koşul: CUDA 12.8 destekli NVIDIA sürücüsü (nvidia.com), Python 3.11 venv.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

GPU testi:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); a=torch.randn(4096,4096,device='cuda'); print((a@a).sum().item())"
```

Beklenen: `True NVIDIA GeForce RTX 5060 Ti` ve bir sayı. Sonra `GET /health` → `"cuda": true`.

**CPU yedeği (bir laptopta):**

```bash
pip install torch torchvision
```

İsteğe bağlı (**1 saat sınırı**): nvdiffrast veya PyTorch3D, cu128 için kaynaktan derleme. Olmazsa NumPy izdüşümü kalır.
