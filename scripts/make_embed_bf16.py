"""Производная копия EXL3-чекпоинта с обычным bf16-эмбеддингом — для TabbyAPI.

Чекпоинт JRamirez-UAB/Qwen3.8-27B-pi-EXL3-3.85bpw-24GB после конвертации
exllamav3 прогнан через сторонний scripts/embed_int8.py: embed_tokens.weight
заменён на embed_tokens.qweight (int8) + embed_tokens.scales (bf16) — формат
плагина OrcaSAQ2 для vLLM. Нативный exllamav3 (любой версии, в т.ч. в TabbyAPI)
этого формата не знает и падает на `Required tensor ...embed_tokens.weight`.

Скрипт делает обратное: embed_tokens.weight = qweight * scales в bf16. Это
ровно те значения, которые exl3-vLLM получает при деквантовании на лету, так
что TabbyAPI и exl3-vLLM считают одну и ту же модель. Остальные файлы —
символьные ссылки на исходник (каталог моделей лаунчера не трогается),
переписывается только shard с эмбеддингом и индекс.

usage: python make_embed_bf16.py SOURCE_DIR DEST_DIR
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = (os.path.abspath(p) for p in sys.argv[1:3])
K = "model.language_model.embed_tokens"
os.makedirs(dst, exist_ok=False)
idx = json.load(open(f"{src}/model.safetensors.index.json"))
shard = idx["weight_map"][f"{K}.qweight"]
for name in os.listdir(src):
    if name not in (shard, "model.safetensors.index.json", "quantization_config.json"):
        os.symlink(f"{src}/{name}", f"{dst}/{name}")

out = {}
with safe_open(f"{src}/{shard}", "pt") as f:
    meta = f.metadata()
    for key in f.keys():
        if key not in (f"{K}.qweight", f"{K}.scales"):
            out[key] = f.get_tensor(key)
    q = f.get_tensor(f"{K}.qweight")
    s = f.get_tensor(f"{K}.scales")
out[f"{K}.weight"] = (q.float() * s.float()[:, None]).to(torch.bfloat16)
print(f"{K}.weight: {tuple(q.shape)} int8 + bf16 scales -> bf16")
save_file(out, f"{dst}/{shard}", metadata=meta)

wm = {k: v for k, v in idx["weight_map"].items() if k not in (f"{K}.qweight", f"{K}.scales")}
wm[f"{K}.weight"] = shard
idx["weight_map"] = dict(sorted(wm.items()))
total = 0
for name in sorted(set(wm.values())):
    with open(f"{dst}/{name}", "rb") as fh:
        header = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
    total += sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__")
idx.setdefault("metadata", {})["total_size"] = total
json.dump(idx, open(f"{dst}/model.safetensors.index.json", "w"), indent=2)

# tensor_storage в quantization_config.json — справочный, но пусть описывает файлы как есть
qc_path = f"{src}/quantization_config.json"
if os.path.exists(qc_path):
    qc = json.load(open(qc_path))
    entry = qc.get("tensor_storage", {}).get(K)
    if entry is not None:
        V, H = q.shape
        entry["stored_tensors"] = {f"{K}.weight": {"shape": [V, H], "n_bytes": 2 * V * H, "dtype": "torch.bfloat16"}}
    json.dump(qc, open(f"{dst}/quantization_config.json", "w"), indent=2)
print("done:", dst)
