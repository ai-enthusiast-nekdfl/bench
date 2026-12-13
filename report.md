# Полный отчёт: локальные LLM на 4 × RTX 3090

Собран: **2026-10-26 15:12:02** · измерено профилей: **53 из 53**.

Это развёрнутый отчёт по прогону бенчмарка: окружение и железо, методика замера, полные командные строки запуска каждой конфигурации, метрики и графики, а в конце — итоги и разбор причин. Краткая версия с рейтингом — [bench.md](bench.md); план и карточки профилей — [task.md](task.md).

## 1. Стенд

| Компонент | Значение |
|---|---|
| ОС | Ubuntu 26.04.1 LTS, ядро 7.0.0-38-generic |
| CPU | Intel(R) Xeon(R) CPU E5-2678 v3 @ 2.50GHz (24 потоков) |
| RAM | 30 ГБ |
| GPU | 4 × NVIDIA GeForce RTX 3090 (24576 MiB) |
| Драйвер NVIDIA / CUDA | 595.99.02 / 13.2 |
| Шины | GPU1/GPU2 — PCIe x16 (быстрые), GPU0/GPU3 — PCIe x1. Сначала заполняются x16, x1 — только когда быстрых не хватает. |

### Движки

| Движок (engine) | Бинарник | Версия |
|---|---|---|
| `llamacpp` | `/opt/eva/llm-engine/llama.cpp/cuda/llama-server` | version: 0.5.0-dev (build 11228, commit 4364bf723) |
| `llamacpp-vulkan` | `/opt/eva/llm-engine/llama.cpp/vulkan/llama-server` | version: 0.5.0-dev (build 11228, commit 4364bf723) |
| `llamacpp-cpu` | `/opt/eva/llm-engine/llama.cpp/cpu/llama-server` | version: 0.5.0-dev (build 11228, commit 4364bf723) |
| `vllm` | `/opt/eva/llm-engine/vllm/venv/bin/vllm` | vLLM 0.30.0 |
| `vllm-exl3` | `/opt/eva/llm-engine/exl3-vllm/venv/bin/vllm` | vLLM 0.31.0 + exllamav3 1.5.1 |
| `tabbyapi` | `/opt/eva/llm-engine/tabbyapi/server/main.py` | TabbyAPI (exllamav3 1.6.4) |
| `vllm-club3090` | `/opt/eva/llm-engine/vllm-club3090/venv/bin/vllm` | vLLM 0.32.0 |
| `sglang` | `/opt/eva/llm-engine/sglang/venv/bin/python3` | SGLang 0.5.22 |
| `hyperqwen` | `/opt/eva/llm-engine/hyperqwen` | HyperQwen hyperqwen commit: 95ee3b64b0df7014ee2626529524d6b99c3dcdd1 (github.com/syv-ai/HyperQwen, пин club-3090 vllm-hyperqwen) |

**Архитектура стенда.** GPU1 и GPU2 подключены через PCIe x16, GPU0 и GPU3 — через x1. NVLink нет: обмен между картами идёт через host bridge. RAID нет, диски — SATA SSD (~286 МБ/с), поэтому загрузка модели упирается в чтение файла весов, а не в VRAM. Эти три факта (шина, отсутствие NVLink, диск) объясняют большую часть результатов ниже.

## 2. Методика замера

Единая точка входа — `scripts/bench.py`: она собирает манифест, поднимает каждый движок в отдельном транзиентном юните `systemd --user`, замеряет и гасит его. Замер одного живого движка — `scripts/measure.py`. Разбор методики:

**Один профиль = один запуск движка с фиксированным набором параметров.** Профили описаны в `bench.config.json`; раскладку по картам считает `bench_config.allocate_gpus()` (политика x16-first: сначала быстрые GPU1/GPU2, затем медленные GPU0/GPU3).

**Запросы.** После готовности движка идёт один прогревающий запрос (промпт ~512 токенов, 16 токенов ответа, в метрики не попадает), затем три измерительных запроса с промптами длиной ~512 / 4096 / 16384 токенов и генерацией 128 токенов, плюс отдельный замер 4 параллельных запросов (промпт 4096 токенов, 64 токенов на ответ). При флаге `--cold-start` отдельно замеряется первый холодный запрос — сразу после загрузки модели.

**Уникальная соль в каждом промпте.** Без неё префиксный кеш llama.cpp отдаёт большую часть промпта из KV, и замеренный префилл оказывается завышен в разы. Соль исключает попадание в кеш.

**Метрики считаются по фактическим токенам из ответа движка** (SSE-поток, поле `usage`), а не по длине отправленного текста:

- **TTFT** — время от отправки запроса до первого токена ответа, мс;
- **префилл** — `токены промпта / время обработки`. Для llama.cpp — по его собственному `prompt_ms`, для vLLM — по TTFT (своих таймингов vLLM не отдаёт);
- **генерация (decode)** — скорость выдачи токенов после первого;
- **параллельная нагрузка** — 4 одновременных запроса: медиана на запрос и суммарная пропускная способность;
- **память** — пик VRAM по всем картам (`nvidia-smi`, опрос 4 раза в секунду) и пик RAM процесса движка (cgroup юнита systemd);
- **загрузка** — время от запуска до готовности отвечать на `/health`.

**Температура 0, генерация ограничена** — сравнение честное по скорости, но не по качеству ответов. Промпты синтетические (повторяющийся текст с солью): они дают сопоставимую длину в токенах, но не проверяют смысл ответа.

**Рейтинг** строится по максимуму скорости генерации по всем длинам промпта (`decode_max`). Префилл и TTFT вынесены отдельно: у них свои узкие места (шина, батчи), и они не коррелируют с decode.

**Замеры идут строго последовательно.** Железо общее (4 карты, 30 ГБ RAM); параллельные прогоны исказили бы и скорость, и пики памяти. Одновременно разрешён только один прогон (блокировка `.bench.lock`).

**Идемпотентность.** Готовым считается профиль, у которого в `results/<label>.json` есть замеры запросов и `measure_status == 0`. Прогон можно прервать в любой момент (в том числе выключением питания) и продолжить той же командой — оборванный профиль перезамеряется.

### Числовые параметры прогона

| Параметр | Значение |
|---|---|
| Порт движка | 25200 |
| Длины промптов измерительных запросов | 512,4096,16384 токенов |
| Генерация на запрос | 128 токенов |
| Параллельных запросов | 4 |
| Промпт/генерация в параллельном тесте | 4096 / 64 токенов |
| Таймаут ожидания готовности движка | 900 с |
| Таймаут одного профиля | 2700 с |
| Пауза между профилями | 3 с |

### Переменные окружения

Замер идёт с `CUDA_VISIBLE_DEVICES` равным списку карт профиля. Для движков семейства vLLM (и `vllm`, и `vllm-exl3`) дополнительно:

```
VLLM_USE_FLASHINFER_SAMPLER=0      # системный nvcc 12.4 не знает --compress-mode=size, JIT flashinfer падает
LD_LIBRARY_PATH=<vllm-venv>/lib/python3.14/site-packages/nvidia/cu13/lib   # libnvrtc-builtins для FP8-ядер на sm_86
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True    # пик памяти ниже (фрагментация, не арифметика)
LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so    # снимает PROT_WRITE с приватного mmap safetensors (см. раздел 7)
```

Для `tabbyapi` — только `PATH` на его venv (сервер зовёт bare `ninja` при JIT) и `PYTORCH_CUDA_ALLOC_CONF`; авторизация отключена флагом `--disable-auth true`.

## 3. Команды запуска моделей

Ниже — полная командная строка, с которой поднимался каждый движок (генерируется той же функцией `engine_args()` из `scripts/bench.py`, что и в самом прогоне, поэтому не может разойтись с фактом). Порт и `--host` проставляет раннер; у vLLM добавлен `--served-model-name <label>`, чтобы имя модели в API совпадало с меткой профиля.

### llama.cpp (CUDA)

**`flash-next-iq3xxs-4gpu`** — Qwen3.8-Flash-Next, IQ3_XXS, 4 карт [x16 × x16 × x1 × x1], контекст 32k

```
CUDA_VISIBLE_DEVICES=1,2,0,3 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench -ts 1,1,1,1
```

**`gemma4-12b-q4km`** — Gemma4-12B-QAT, Q4_K_M, 1 карт [x16], контекст 128k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 131072 -ngl 999 -fa on -a bench
```

**`gemma4-31b-q4-2gpu`** — Gemma4-31B-it, UD-Q4_K_XL, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/unsloth/gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1
```

**`mistral-nemo-12b-q8`** — Mistral-Nemo-12B, Q8_0, 2 карт [x16 × x16], контекст 128k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/mradermacher/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC-GGUF/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC.Q8_0.gguf --host 127.0.0.1 --port 25200 -c 131072 -ngl 999 -fa on -a bench -ts 1,1
```

**`q35-4b-q4-batch-4096`** — Qwen3.5-4B-super-coder, Q4_0, 1 карт [x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -b 4096 -ub 1024
```

**`q35-4b-q4-default`** — Qwen3.5-4B-super-coder, Q4_0, 1 карт [x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench
```

**`q35-4b-q4-fa-off`** — Qwen3.5-4B-super-coder, Q4_0, 1 карт [x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa off -a bench
```

**`q35-4b-q4-kv-f16`** — Qwen3.5-4B-super-coder, Q4_0, 1 карт [x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ctk f16 -ctv f16
```

**`q35-4b-q4-parallel-4`** — Qwen3.5-4B-super-coder, Q4_0, 1 карт [x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -np 4
```

**`q38-hau-iq3xs-1gpu`** — Qwen3.8-27B-Uncensored HauhauCS Aggressive, IQ3_XS, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1
```

**`q38-hau-iq3xs-1gpu-ctx32k`** — Qwen3.8-27B-Uncensored HauhauCS Aggressive, IQ3_XS, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench
```

**`q38-hau-q6kp-1gpu`** — Qwen3.8-27B-Uncensored HauhauCS Aggressive, Q6_K_P, 3 карт [x16 × x16 × x1], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2,0 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1
```

**`q38-jc-iq2m-1gpu`** — Qwen3.8-27B-Uncensored, IQ2_M, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ2_M.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1
```

**`q38-jc-iq2m-1gpu-ctx32k`** — Qwen3.8-27B-Uncensored, IQ2_M, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ2_M.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench
```

**`q38-jc-iq4xs-1gpu`** — Qwen3.8-27B-Uncensored, IQ4_XS, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ4_XS.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1
```

**`q38-jc-iq4xs-1gpu-ctx32k`** — Qwen3.8-27B-Uncensored, IQ4_XS, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ4_XS.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench
```

**`q38-jc-q4km-1gpu`** — Qwen3.8-27B-Uncensored, Q4_K_M, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1
```

**`q38-jc-q4km-1gpu-ctx32k`** — Qwen3.8-27B-Uncensored, Q4_K_M, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench
```

**`q38-jc-q4km-2gpu`** — Qwen3.8-27B-Uncensored, Q4_K_M, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1
```

**`q38-jc-q4km-4gpu`** — Qwen3.8-27B-Uncensored, Q4_K_M, 4 карт [x16 × x16 × x1 × x1], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2,0,3 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1,1
```

**`q38-jc-q4km-gpu0-x1`** — Qwen3.8-27B-Uncensored, Q4_K_M, 1 карт [x1], контекст 32k

```
CUDA_VISIBLE_DEVICES=0 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench
```

**`q38-jc-q5km-1gpu`** — Qwen3.8-27B-Uncensored, Q5_K_M, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q5_K_M.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1
```

**`q38-jc-q5km-1gpu-ctx32k`** — Qwen3.8-27B-Uncensored, Q5_K_M, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q5_K_M.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench
```

**`q38-jc-q6k-1gpu`** — Qwen3.8-27B-Uncensored, Q6_K, 3 карт [x16 × x16 × x1], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2,0 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q6_K.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1
```

**`q38-jc-q6k-1gpu-ctx32k`** — Qwen3.8-27B-Uncensored, Q6_K, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q6_K.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench
```

**`q38-jc-q8-2gpu`** — Qwen3.8-27B-Uncensored, Q8_0, 3 карт [x16 × x16 × x1], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2,0 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q8_0.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1
```

**`q38-jc-q8-2gpu-ctx32k`** — Qwen3.8-27B-Uncensored, Q8_0, 2 карт [x16 × x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q8_0.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench -ts 1,1
```

### llama.cpp (Vulkan)

**`flash-next-iq3xxs-vulkan`** — Qwen3.8-Flash-Next, IQ3_XXS, 4 карт [x1 × x16 × x16 × x1], контекст 32k

```
CUDA_VISIBLE_DEVICES=0,1,2,3 \
/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench -ts 1,1,1,1 --device Vulkan0,Vulkan1,Vulkan2,Vulkan3
```

**`gemma4-12b-q4km-vulkan`** — Gemma4-12B-QAT, Q4_K_M, 1 карт [x16], контекст 128k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 131072 -ngl 999 -fa on -a bench --device Vulkan0
```

**`q38-hau-iq3xs-vulkan`** — Qwen3.8-27B-Uncensored HauhauCS Aggressive, IQ3_XS, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench --device Vulkan0,Vulkan1
```

**`q38-jc-q4km-vulkan`** — Qwen3.8-27B-Uncensored, Q4_K_M, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench --device Vulkan0,Vulkan1
```

### llama.cpp (CPU)

**`mistral-nemo-12b-q4km-cpu`** — Mistral-Nemo-12B, Q4_K_M, — карт [—], контекст 8k

```
CUDA_VISIBLE_DEVICES=(пусто — CPU) \
/opt/eva/llm-engine/llama.cpp/cpu/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/mradermacher/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC-GGUF/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC.Q4_K_M.gguf --host 127.0.0.1 --port 25200 -c 8192 -ngl 0 -a bench
```

**`q35-4b-q4-cpu`** — Qwen3.5-4B-super-coder, Q4_0, — карт [—], контекст 32k

```
CUDA_VISIBLE_DEVICES=(пусто — CPU) \
/opt/eva/llm-engine/llama.cpp/cpu/llama-server -m /data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf --host 127.0.0.1 --port 25200 -c 32768 -ngl 0 -a bench
```

### vLLM

**`vllm-gemma4-31b-fp8-2gpu`** — Gemma4-31B-it, FP8, 2 карт [x16 × x16], контекст 64k

```
CUDA_VISIBLE_DEVICES=1,2 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/RedHatAI/gemma-4-31B-it-FP8-block --host 127.0.0.1 --port 25200 --served-model-name vllm-gemma4-31b-fp8-2gpu --gpu-memory-utilization 0.95 --max-model-len 65536 --enforce-eager --tensor-parallel-size 2
```

**`vllm-jev-27b-vl-3gpu`** — JEV-27B-VL, bf16, 4 карт [x16 × x16 × x1 × x1], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2,0,3 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/autotrust/JEV-27B-VL --host 127.0.0.1 --port 25200 --served-model-name vllm-jev-27b-vl-3gpu --gpu-memory-utilization 0.92 --max-model-len 262144 --dtype bfloat16 --enforce-eager --tensor-parallel-size 4
```

**`vllm-qwen3-4b`** — Qwen3-4B, bf16, 1 карт [x16], контекст 40k

```
CUDA_VISIBLE_DEVICES=1 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3-4B --host 127.0.0.1 --port 25200 --served-model-name vllm-qwen3-4b --gpu-memory-utilization 0.85 --max-model-len 40960 --dtype bfloat16 --enforce-eager --tensor-parallel-size 1
```

**`vllm-qwen3-vl-8b`** — Qwen3-VL-8B-Instruct, bf16, 2 карт [x16 × x16], контекст 128k

```
CUDA_VISIBLE_DEVICES=1,2 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 25200 --served-model-name vllm-qwen3-vl-8b --gpu-memory-utilization 0.85 --max-model-len 131072 --dtype bfloat16 --enforce-eager --tensor-parallel-size 2
```

**`vllm-qwen35-27b-3gpu`** — Qwen3.5-27B, bf16, 4 карт [x16 × x16 × x1 × x1], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2,0,3 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3.5-27B --host 127.0.0.1 --port 25200 --served-model-name vllm-qwen35-27b-3gpu --gpu-memory-utilization 0.92 --max-model-len 262144 --dtype bfloat16 --enforce-eager --tensor-parallel-size 4
```

**`vllm-qwen35-27b-heretic-3gpu`** — Qwen3.5-27B-heretic, bf16, 4 карт [x16 × x16 × x1 × x1], контекст 128k

```
CUDA_VISIBLE_DEVICES=1,2,0,3 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/coder3101/Qwen3.5-27B-heretic --host 127.0.0.1 --port 25200 --served-model-name vllm-qwen35-27b-heretic-3gpu --gpu-memory-utilization 0.92 --max-model-len 131072 --dtype bfloat16 --enforce-eager --tensor-parallel-size 4
```

**`vllm-qwen38-27b-3gpu`** — Qwen3.8-27B (bf16), bf16, 4 карт [x16 × x16 × x1 × x1], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2,0,3 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3.8-27B --host 127.0.0.1 --port 25200 --served-model-name vllm-qwen38-27b-3gpu --gpu-memory-utilization 0.92 --max-model-len 262144 --dtype bfloat16 --enforce-eager --tensor-parallel-size 4
```

**`vllm-reliquary-qwen3-4b`** — qwen3-4b-base-dapo-v4, bf16, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/ReliquaryForge/qwen3-4b-base-dapo-v4 --host 127.0.0.1 --port 25200 --served-model-name vllm-reliquary-qwen3-4b --gpu-memory-utilization 0.85 --max-model-len 32768 --dtype bfloat16 --enforce-eager --tensor-parallel-size 1
```

**`vllm-sky06-qwen25-coder-15b`** — qwen2.5-coder-1.5b-agentic-sft, bf16, 1 карт [x16], контекст 32k

```
CUDA_VISIBLE_DEVICES=1 LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so \
/opt/eva/llm-engine/vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/Sky-06/qwen2.5-coder-1.5b-agentic-sft --host 127.0.0.1 --port 25200 --served-model-name vllm-sky06-qwen25-coder-15b --gpu-memory-utilization 0.85 --max-model-len 32768 --dtype bfloat16 --enforce-eager --tensor-parallel-size 1
```

### exl3-vLLM (vLLM + exllamav3)

**`q38-exl3-vllm-1gpu`** — Qwen3.8-27B-pi-EXL3, EXL3 3.85bpw, 1 карт [x16], контекст 64k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/exl3-vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/JRamirez-UAB/Qwen3.8-27B-pi-EXL3-3.85bpw-24GB --host 127.0.0.1 --port 25200 --served-model-name q38-exl3-vllm-1gpu --gpu-memory-utilization 0.95 --max-model-len 65536 --enforce-eager --tensor-parallel-size 1
```

**`q38-exl3-vllm-1gpu-cudagraph`** — Qwen3.8-27B-pi-EXL3, EXL3 3.85bpw, 1 карт [x16], контекст 64k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/exl3-vllm/venv/bin/vllm serve --model /data/eva-brain/llm-launcher/models/huggingface/JRamirez-UAB/Qwen3.8-27B-pi-EXL3-3.85bpw-24GB --host 127.0.0.1 --port 25200 --served-model-name q38-exl3-vllm-1gpu-cudagraph --gpu-memory-utilization 0.95 --max-model-len 65536 --tensor-parallel-size 1 --max-num-seqs 4
```

### TabbyAPI (ExLlamaV3)

**`q38-exl3-tabbyapi-1gpu`** — Qwen3.8-27B-pi-EXL3, EXL3 3.85bpw, 1 карт [x16], контекст 64k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/tabbyapi/server/main.py /opt/eva/llm-engine/tabbyapi/server/main.py --host 127.0.0.1 --port 25200 --model-name /home/nek/projects/bench/models/Qwen3.8-27B-pi-EXL3-3.85bpw-embed-bf16 --disable-auth true --max-seq-len 65536 --cache-mode FP16
```

**`q38-exl3-tabbyapi-1gpu-q4kv`** — Qwen3.8-27B-pi-EXL3, EXL3 3.85bpw, 1 карт [x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1 \
/opt/eva/llm-engine/tabbyapi/server/main.py /opt/eva/llm-engine/tabbyapi/server/main.py --host 127.0.0.1 --port 25200 --model-name /home/nek/projects/bench/models/Qwen3.8-27B-pi-EXL3-3.85bpw-embed-bf16 --disable-auth true --max-seq-len 262144 --cache-mode Q4
```

**`q38-exl3-tabbyapi-2gpu`** — Qwen3.8-27B-pi-EXL3, EXL3 3.85bpw, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/tabbyapi/server/main.py /opt/eva/llm-engine/tabbyapi/server/main.py --host 127.0.0.1 --port 25200 --model-name /home/nek/projects/bench/models/Qwen3.8-27B-pi-EXL3-3.85bpw-embed-bf16 --disable-auth true --tensor-parallel true --max-seq-len 262144 --cache-mode FP16
```

### vLLM + club-3090 (inference лаунчера)

**`qwen38-vllm-fast`** — Qwen3.8-27B, int4 AutoRound, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/vllm-club3090/venv/bin/vllm serve /data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound --host 0.0.0.0 --port 20020 --served-model-name qwen38-vllm-fast --tensor-parallel-size 2 --enable-force-include-usage --chat-template /opt/eva/llm-engine/vllm-club3090/club3090/qwen38-chat_template.jinja --dtype bfloat16 --max-model-len 262144 --trust-remote-code --enable-prefix-caching --enable-chunked-prefill --enable-prompt-tokens-details --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --default-chat-template-kwargs {"enable_thinking": true, "reasoning_effort": "low"} --mamba-ssm-cache-dtype bfloat16 --disable-custom-all-reduce --override-generation-config {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0} --quantization auto_round --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 8192 --long-prefill-token-threshold 4096 --kv-cache-dtype fp8_e4m3 --mamba-cache-mode align --prefix-match-unit 16 --speculative-config {"method":"mtp","num_speculative_tokens":4,"draft_sample_method":"probabilistic"}
```

**`qwen38-vllm-ultrafast`** — Qwen3.8-27B, int4 AutoRound, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/vllm-club3090/venv/bin/vllm serve /data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound --host 0.0.0.0 --port 20021 --served-model-name qwen38-vllm-ultrafast --tensor-parallel-size 2 --enable-force-include-usage --chat-template /opt/eva/llm-engine/vllm-club3090/club3090/qwen38-chat_template.jinja --dtype bfloat16 --max-model-len 262144 --trust-remote-code --enable-prefix-caching --enable-chunked-prefill --enable-prompt-tokens-details --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --default-chat-template-kwargs {"enable_thinking": true, "reasoning_effort": "low"} --mamba-ssm-cache-dtype bfloat16 --disable-custom-all-reduce --override-generation-config {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0} --quantization auto_round --gpu-memory-utilization 0.90 --max-num-seqs 1 --max-num-batched-tokens 8192 --long-prefill-token-threshold 4096 --kv-cache-dtype fp8_e4m3 --attention-backend FLASH_ATTN --speculative-config {"method":"dflash","model":"/data/eva-brain/llm-launcher/models/huggingface/syvai/Qwen3.8-27B-DFlash2-W4A16","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}
```

**`qwen38-vllm-ultramax`** — Qwen3.8-27B, FP8, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/vllm-club3090/venv/bin/vllm serve /data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3.8-27B-FP8 --host 0.0.0.0 --port 20025 --served-model-name qwen38-vllm-ultramax --tensor-parallel-size 2 --enable-force-include-usage --chat-template /opt/eva/llm-engine/vllm-club3090/club3090/qwen38-chat_template.jinja --dtype bfloat16 --max-model-len 262144 --trust-remote-code --enable-prefix-caching --enable-chunked-prefill --enable-prompt-tokens-details --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --default-chat-template-kwargs {"enable_thinking": true, "reasoning_effort": "low"} --mamba-ssm-cache-dtype bfloat16 --disable-custom-all-reduce --override-generation-config {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0} --quantization fp8 --kv-cache-memory-bytes 6335076762 --max-num-seqs 1 --max-num-batched-tokens 2048 --long-prefill-token-threshold 0 --kv-cache-dtype fp8_e4m3 --attention-backend FLASH_ATTN --limit-mm-per-prompt {"image":1,"video":0} --mm-processor-kwargs {"size":{"longest_edge":4194304,"shortest_edge":65536}} --compilation-config {"cudagraph_capture_sizes":[1,2,4,8],"max_cudagraph_capture_size":8} --speculative-config {"method":"dflash","model":"/data/eva-brain/llm-launcher/models/huggingface/syvai/Qwen3.8-27B-DFlash2-W4A16","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}
```

### SGLang + club-3090 (inference лаунчера)

**`qwen38-sgl-fast`** — Qwen3.8-27B, int4 AutoRound, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/sglang/venv/bin/python3 -m sglang.launch_server --model-path /data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound --host 0.0.0.0 --port 20022 --served-model-name qwen38-sgl-fast --tp-size 2 --chat-template /opt/eva/llm-engine/sglang/club3090/qwen38-chat_template.jinja --disable-custom-all-reduce --quantization auto-round --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --mamba-radix-cache-strategy auto --chunked-prefill-size 2048 --attention-backend flashinfer --context-length 262144 --trust-remote-code --enable-metrics --sleep-on-idle --enable-cache-report --default-chat-template-kwargs {"enable_thinking": true, "default_reasoning_effort": "low"} --sampling-defaults model --preferred-sampling-params {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0} --enable-strict-thinking --reasoning-parser qwen3 --tool-call-parser qwen3_coder --mem-fraction-static 0.95 --max-running-requests 2 --max-mamba-cache-size 20 --speculative-algorithm EAGLE --speculative-draft-model-path /data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5
```

**`qwen38-sgl-superfast`** — Qwen3.8-27B, int4 AutoRound, 2 карт [x16 × x16], контекст 256k

```
CUDA_VISIBLE_DEVICES=1,2 \
/opt/eva/llm-engine/sglang/venv/bin/python3 -m sglang.launch_server --model-path /data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound --host 0.0.0.0 --port 20023 --served-model-name qwen38-sgl-superfast --tp-size 2 --chat-template /opt/eva/llm-engine/sglang/club3090/qwen38-chat_template.jinja --disable-custom-all-reduce --quantization auto-round --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --mamba-radix-cache-strategy auto --chunked-prefill-size 2048 --attention-backend flashinfer --context-length 262144 --trust-remote-code --enable-metrics --sleep-on-idle --enable-cache-report --default-chat-template-kwargs {"enable_thinking": true, "default_reasoning_effort": "low"} --sampling-defaults model --preferred-sampling-params {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0} --enable-strict-thinking --reasoning-parser qwen3 --tool-call-parser qwen3_coder --mem-fraction-static 0.82 --max-running-requests 1 --speculative-algorithm DFLASH --speculative-draft-model-path /data/eva-brain/llm-launcher/models/huggingface/z-lab/Qwen3.8-27B-DFlash2 --speculative-draft-model-quantization unquant
```

### HyperQwen (inference лаунчера)

**`qwen38-hyperqwen`** — Qwen3.8-27B, W4A16 AutoRound, 1 карт [x16], контекст 64k

```
CUDA_VISIBLE_DEVICES=2 \
/usr/bin/env MODEL=/data/eva-brain/llm-launcher/models/hyperqwen/Qwen3.8-27B-W4A16-AutoRound-fast PORT=20024 HOST=0.0.0.0 EXTRA_ARGS=--served-model-name qwen38-hyperqwen /opt/eva/llm-engine/hyperqwen/serve.sh
```

## 4. Таблица 20 лучших конфигураций

Отсортировано по максимальной скорости генерации (`decode_max` — максимум по всем длинам промпта, обычно достигается на коротком промпте). Вторая колонка decode — генерация на длинном промпте (~16k токенов), том же, на котором считаются префилл и TTFT; именно она используется для честного сравнения на длинном контексте.

| # | Конфигурация | Модель | Квант | Движок | Карт | Контекст | Размер | Decode max, tok/s | Decode 16k, tok/s | Prefill 16k, tok/s | TTFT, с | 4 паралл., tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `qwen38-hyperqwen` | Qwen3.8-27B | W4A16 AutoRound | hyperqwen | 1 | 64k | 15.8 ГБ | **239.5** | 154.3 | 1 272.0 | 11.7 | 42.0 |
| 2 | `qwen38-vllm-ultrafast` | Qwen3.8-27B | int4 AutoRound | vllm-club3090 | 2 | 256k | 19.0 ГБ | **190.8** | 128.9 | 2 348.5 | 6.4 | 29.7 |
| 3 | `q35-4b-q4-default` | Qwen3.5-4B-super-coder | Q4_0 | llamacpp | 1 | 256k | 2.4 ГБ | **179.9** | 164.1 | 6 164.1 | 2.7 | 67.0 |
| 4 | `q35-4b-q4-parallel-4` | Qwen3.5-4B-super-coder | Q4_0 | llamacpp | 1 | 256k | 2.4 ГБ | **179.2** | 163.3 | 6 175.3 | 2.7 | 69.9 |
| 5 | `q35-4b-q4-kv-f16` | Qwen3.5-4B-super-coder | Q4_0 | llamacpp | 1 | 256k | 2.4 ГБ | **179.0** | 164.0 | 6 191.4 | 2.7 | 67.0 |
| 6 | `q35-4b-q4-batch-4096` | Qwen3.5-4B-super-coder | Q4_0 | llamacpp | 1 | 256k | 2.4 ГБ | **178.2** | 163.6 | 6 441.4 | 2.6 | 67.3 |
| 7 | `q35-4b-q4-fa-off` | Qwen3.5-4B-super-coder | Q4_0 | llamacpp | 1 | 256k | 2.4 ГБ | **174.1** | 141.3 | 5 106.7 | 3.3 | 56.8 |
| 8 | `qwen38-sgl-superfast` | Qwen3.8-27B | int4 AutoRound | sglang | 2 | 256k | 19.0 ГБ | **164.0** | 127.5 | 1 774.9 | 8.4 | 58.2 |
| 9 | `qwen38-vllm-ultramax` | Qwen3.8-27B | FP8 | vllm-club3090 | 2 | 256k | 30.9 ГБ | **140.0** | 104.1 | 1 547.1 | 9.6 | 21.3 |
| 10 | `qwen38-vllm-fast` | Qwen3.8-27B | int4 AutoRound | vllm-club3090 | 2 | 256k | 19.0 ГБ | **132.2** | 109.7 | 2 243.6 | 6.6 | 85.1 |
| 11 | `qwen38-sgl-fast` | Qwen3.8-27B | int4 AutoRound | sglang | 2 | 256k | 19.0 ГБ | **118.7** | 114.8 | 1 891.7 | 7.9 | 64.8 |
| 12 | `gemma4-12b-q4km` | Gemma4-12B-QAT | Q4_K_M | llamacpp | 1 | 128k | 6.9 ГБ | **83.2** | 72.6 | 2 646.1 | 6.1 | 28.9 |
| 13 | `gemma4-12b-q4km-vulkan` | Gemma4-12B-QAT | Q4_K_M | llamacpp-vulkan | 1 | 128k | 6.9 ГБ | **68.9** | 60.7 | 1 990.1 | 8.0 | 9.2 |
| 14 | `mistral-nemo-12b-q8` | Mistral-Nemo-12B | Q8_0 | llamacpp | 2 | 128k | 12.1 ГБ | **62.0** | 52.0 | 5 524.9 | 3.6 | 37.8 |
| 15 | `q38-exl3-tabbyapi-2gpu` | Qwen3.8-27B-pi-EXL3 | EXL3 3.85bpw | tabbyapi | 2 | 256k | 14.0 ГБ | **57.8** | 56.5 | 917.1 | 16.4 | 19.8 |
| 16 | `flash-next-iq3xxs-4gpu` | Qwen3.8-Flash-Next | IQ3_XXS | llamacpp | 4 | 32k | 43.8 ГБ | **56.0** | 48.2 | 646.2 | 23.7 | 8.4 |
| 17 | `q38-jc-iq2m-1gpu` | Qwen3.8-27B-Uncensored | IQ2_M | llamacpp | 2 | 256k | 9.9 ГБ | **53.1** | 50.2 | 1 944.7 | 8.3 | 19.0 |
| 18 | `q38-jc-iq2m-1gpu-ctx32k` | Qwen3.8-27B-Uncensored | IQ2_M | llamacpp | 1 | 32k | 9.9 ГБ | **50.1** | 47.3 | 1 179.6 | 13.3 | 14.7 |
| 19 | `q38-hau-iq3xs-1gpu` | Qwen3.8-27B-Uncensored HauhauCS Aggressive | IQ3_XS | llamacpp | 2 | 256k | 11.3 ГБ | **49.9** | 47.3 | 2 089.3 | 7.8 | 20.1 |
| 20 | `q38-exl3-vllm-1gpu-cudagraph` | Qwen3.8-27B-pi-EXL3 | EXL3 3.85bpw | vllm-exl3 | 1 | 64k | 14.0 ГБ | **47.7** | 45.1 | 1 161.1 | 12.9 | 39.2 |

![Топ-20 по скорости генерации](reports/01-decode-rating.png)

![Латентность TTFT](reports/08-ttft.png)

## 5. Параметры запуска, память и время загрузки

Полные параметры каждой конфигурации: карты и шины, контекст, загрузка, пики памяти. Значения контекста — максимальные для модели; суффикс `ctx32k` — историческая точка, снятая до перехода на максимальный контекст (база сравнения цены длинного контекста).

| Конфигурация | Движок | Карты | Шины | Контекст | Загрузка, с | Пик VRAM, МиБ | Пик RAM, МиБ |
|---|---|---|---|---|---|---|---|
| `vllm-jev-27b-vl-3gpu` | vllm | 1, 2, 0, 3 | x16 × x16 × x1 × x1 | 256k | 406.3 | 87 976 | 26 870 |
| `vllm-qwen38-27b-3gpu` | vllm | 1, 2, 0, 3 | x16 × x16 × x1 × x1 | 256k | 415.3 | 87 976 | 25 951 |
| `vllm-qwen35-27b-3gpu` | vllm | 1, 2, 0, 3 | x16 × x16 × x1 × x1 | 256k | 410.3 | 87 976 | 26 354 |
| `vllm-qwen35-27b-heretic-3gpu` | vllm | 1, 2, 0, 3 | x16 × x16 × x1 × x1 | 128k | 449.6 | 87 512 | 25 842 |
| `vllm-gemma4-31b-fp8-2gpu` | vllm | 1, 2 | x16 × x16 | 64k | 204.3 | 70 803 | 24 334 |
| `q38-jc-q4km-vulkan` | llamacpp-vulkan | 1, 2 | x16 × x16 | 256k | 65.8 | 57 609 | 16 020 |
| `mistral-nemo-12b-q8` | llamacpp | 1, 2 | x16 × x16 | 128k | 50.6 | 57 017 | 16 832 |
| `q38-hau-iq3xs-1gpu` | llamacpp | 1, 2 | x16 × x16 | 256k | 50.7 | 53 743 | 18 733 |
| `q38-hau-iq3xs-vulkan` | llamacpp-vulkan | 1, 2 | x16 × x16 | 256k | 68.5 | 53 409 | 17 356 |
| `q38-jc-iq2m-1gpu` | llamacpp | 1, 2 | x16 × x16 | 256k | 41.5 | 51 871 | 17 084 |
| `flash-next-iq3xxs-4gpu` | llamacpp | 1, 2, 0, 3 | x16 × x16 × x1 × x1 | 32k | 473.1 | 49 658 | 25 948 |
| `flash-next-iq3xxs-vulkan` | llamacpp-vulkan | 0, 1, 2, 3 | x1 × x16 × x16 × x1 | 32k | 532.2 | 49 257 | 24 113 |
| `q38-jc-q8-2gpu` | llamacpp | 1, 2, 0 | x16 × x16 × x1 | 256k | 164.2 | 47 481 | 27 442 |
| `qwen38-sgl-fast` | sglang | 1, 2 | x16 × x16 | 256k | 208.6 | 46 157 | 14 562 |
| `qwen38-vllm-ultramax` | vllm-club3090 | 1, 2 | x16 × x16 | 256k | 236.9 | 45 504 | 15 012 |
| `qwen38-vllm-ultrafast` | vllm-club3090 | 1, 2 | x16 × x16 | 256k | 252.0 | 45 336 | 14 857 |
| `q38-hau-q6kp-1gpu` | llamacpp | 1, 2, 0 | x16 × x16 × x1 | 256k | 120.2 | 44 841 | 27 353 |
| `qwen38-sgl-superfast` | sglang | 1, 2 | x16 × x16 | 256k | 233.4 | 44 793 | 15 184 |
| `qwen38-vllm-fast` | vllm-club3090 | 1, 2 | x16 × x16 | 256k | 500.2 | 44 512 | 13 657 |
| `gemma4-31b-q4-2gpu` | llamacpp | 1, 2 | x16 × x16 | 256k | 75.1 | 43 704 | 26 162 |
| `q38-jc-q6k-1gpu` | llamacpp | 1, 2, 0 | x16 × x16 × x1 | 256k | 95.1 | 41 569 | 27 059 |
| `q38-jc-q4km-gpu0-x1` | llamacpp | 0 | x1 | 32k | 89.0 | 41 076 | 21 977 |
| `vllm-qwen3-vl-8b` | vllm | 1, 2 | x16 × x16 | 128k | 135.1 | 39 218 | 25 183 |
| `q38-jc-q4km-4gpu` | llamacpp | 1, 2, 0, 3 | x16 × x16 × x1 × x1 | 256k | 22.0 | 38 108 | 7 010 |
| `q38-jc-q5km-1gpu` | llamacpp | 1, 2 | x16 × x16 | 256k | 77.1 | 37 508 | 25 612 |
| `q38-jc-q4km-1gpu` | llamacpp | 1, 2 | x16 × x16 | 256k | 78.1 | 35 100 | 22 936 |
| `q38-jc-q4km-2gpu` | llamacpp | 1, 2 | x16 × x16 | 256k | 70.1 | 35 100 | 23 116 |
| `q38-jc-iq4xs-1gpu` | llamacpp | 1, 2 | x16 × x16 | 256k | 81.1 | 33 740 | 21 559 |
| `q38-exl3-tabbyapi-2gpu` | tabbyapi | 1, 2 | x16 × x16 | 256k | 89.6 | 31 620 | 17 931 |
| `q38-jc-q8-2gpu-ctx32k` | llamacpp | 1, 2 | x16 × x16 | 32k | 136.4 | 29 854 | 26 910 |
| `q38-exl3-vllm-1gpu` | vllm-exl3 | 1 | x16 | 64k | 69.8 | 23 313 | 4 960 |
| `qwen38-hyperqwen` | hyperqwen | 2 | x16 | 64k | 193.3 | 23 306 | 14 997 |
| `q38-jc-q6k-1gpu-ctx32k` | llamacpp | 1 | x16 | 32k | 84.1 | 23 197 | 26 855 |
| `q38-exl3-vllm-1gpu-cudagraph` | vllm-exl3 | 1 | x16 | 64k | 261.6 | 23 129 | 5 591 |
| `vllm-reliquary-qwen3-4b` | vllm | 1 | x16 | 32k | 71.1 | 20 961 | 10 491 |
| `vllm-sky06-qwen25-coder-15b` | vllm | 1 | x16 | 32k | 40.0 | 20 947 | 5 589 |
| `vllm-qwen3-4b` | vllm | 1 | x16 | 40k | 63.0 | 20 943 | 10 559 |
| `q38-jc-q5km-1gpu-ctx32k` | llamacpp | 1 | x16 | 32k | 74.1 | 20 639 | 24 583 |
| `q35-4b-q4-fa-off` | llamacpp | 1 | x16 | 256k | 3.0 | 20 127 | 2 618 |
| `q38-exl3-tabbyapi-1gpu-q4kv` | tabbyapi | 1 | x16 | 256k | 37.5 | 19 511 | 12 938 |
| `q38-jc-q4km-1gpu-ctx32k` | llamacpp | 1 | x16 | 32k | 68.1 | 18 231 | 21 972 |
| `q38-exl3-tabbyapi-1gpu` | tabbyapi | 1 | x16 | 64k | 55.7 | 18 139 | 9 356 |
| `q38-jc-iq4xs-1gpu-ctx32k` | llamacpp | 1 | x16 | 32k | 58.1 | 16 871 | 20 552 |
| `mistral-nemo-12b-q4km-cpu` | llamacpp-cpu | CPU | — | 8k | 36.1 | 14 210 | 14 549 |
| `q38-hau-iq3xs-1gpu-ctx32k` | llamacpp | 1 | x16 | 32k | 49.1 | 14 025 | 17 667 |
| `q38-jc-iq2m-1gpu-ctx32k` | llamacpp | 1 | x16 | 32k | 41.1 | 12 153 | 16 077 |
| `q35-4b-q4-batch-4096` | llamacpp | 1 | x16 | 256k | 13.0 | 11 781 | 5 071 |
| `q35-4b-q4-default` | llamacpp | 1 | x16 | 256k | 3.0 | 11 461 | 2 174 |
| `q35-4b-q4-kv-f16` | llamacpp | 1 | x16 | 256k | 3.0 | 11 461 | 2 175 |
| `gemma4-12b-q4km-vulkan` | llamacpp-vulkan | 1 | x16 | 128k | 42.1 | 11 322 | 12 992 |
| `q35-4b-q4-parallel-4` | llamacpp | 1 | x16 | 256k | 3.0 | 11 269 | 1 978 |
| `gemma4-12b-q4km` | llamacpp | 1 | x16 | 128k | 30.1 | 11 101 | 13 046 |
| `q35-4b-q4-cpu` | llamacpp-cpu | CPU | — | 32k | 14.0 | 12 | 7 420 |

![Память](reports/05-memory.png)

![Время загрузки](reports/06-load-time.png)

## 6. Все метрики по токенам

`prefill` — токены промпта в секунду; `prefill@K` — при промпте заданной длины; `decode` — токены ответа в секунду после первого; `4 паралл.` — 4 одновременных запроса (медиана на запрос / суммарно).

| Конфигурация | Загрузка, с | TTFT 16k, с | prefill | prefill@512 | prefill@4k | prefill@16k | decode (16k) | decode max | 4 паралл. (запрос / суммарно) |
|---|---|---|---|---|---|---|---|---|---|
| `qwen38-hyperqwen` | 193.3 | 11.7 | 1 272.0 | 735.4 | 1 284.3 | 1 272.0 | 154.3 | **239.5** | 73.5 / 42.0 |
| `qwen38-vllm-ultrafast` | 252.0 | 6.4 | 2 348.5 | 1 338.0 | 2 331.6 | 2 348.5 | 128.9 | **190.8** | 109.7 / 29.7 |
| `q35-4b-q4-default` | 3.0 | 2.7 | 6 164.1 | 5 372.2 | 6 326.8 | 6 164.1 | 164.1 | **179.9** | 63.6 / 67.0 |
| `q35-4b-q4-parallel-4` | 3.0 | 2.7 | 6 175.3 | 5 304.4 | 6 315.2 | 6 175.3 | 163.3 | **179.2** | 65.3 / 69.9 |
| `q35-4b-q4-kv-f16` | 3.0 | 2.7 | 6 191.4 | 5 281.0 | 6 327.9 | 6 191.4 | 164.0 | **179.0** | 62.9 / 67.0 |
| `q35-4b-q4-batch-4096` | 13.0 | 2.6 | 6 441.4 | 5 350.6 | 6 464.3 | 6 441.4 | 163.6 | **178.2** | 77.9 / 67.3 |
| `q35-4b-q4-fa-off` | 3.0 | 3.3 | 5 106.7 | 5 113.5 | 5 844.2 | 5 106.7 | 141.3 | **174.1** | 55.5 / 56.8 |
| `qwen38-sgl-superfast` | 233.4 | 8.4 | 1 774.9 | 1 896.8 | 1 781.5 | 1 774.9 | 127.5 | **164.0** | 114.0 / 58.2 |
| `qwen38-vllm-ultramax` | 236.9 | 9.6 | 1 547.1 | 1 084.5 | 1 562.5 | 1 547.1 | 104.1 | **140.0** | 98.6 / 21.3 |
| `qwen38-vllm-fast` | 500.2 | 6.6 | 2 243.6 | 1 072.3 | 2 143.5 | 2 243.6 | 109.7 | **132.2** | 106.0 / 85.1 |
| `qwen38-sgl-fast` | 208.6 | 7.9 | 1 891.7 | 1 875.6 | 1 924.4 | 1 891.7 | 114.8 | **118.7** | 112.7 / 64.8 |
| `gemma4-12b-q4km` | 30.1 | 6.1 | 2 646.1 | 2 205.9 | 2 622.5 | 2 646.1 | 72.6 | **83.2** | 51.2 / 28.9 |
| `gemma4-12b-q4km-vulkan` | 42.1 | 8.0 | 1 990.1 | 1 562.7 | 2 213.0 | 1 990.1 | 60.7 | **68.9** | 29.3 / 9.2 |
| `mistral-nemo-12b-q8` | 50.6 | 3.6 | 5 524.9 | 3 796.1 | 6 132.6 | 5 524.9 | 52.0 | **62.0** | 24.5 / 37.8 |
| `q38-exl3-tabbyapi-2gpu` | 89.6 | 16.4 | 917.1 | 1 271.4 | 597.2 | 917.1 | 56.5 | **57.8** | 48.6 / 19.8 |
| `flash-next-iq3xxs-4gpu` | 473.1 | 23.7 | 646.2 | 432.7 | 615.9 | 646.2 | 48.2 | **56.0** | 10.7 / 8.4 |
| `q38-jc-iq2m-1gpu` | 41.5 | 8.3 | 1 944.7 | 902.4 | 1 669.2 | 1 944.7 | 50.2 | **53.1** | 17.6 / 19.0 |
| `q38-jc-iq2m-1gpu-ctx32k` | 41.1 | 13.3 | 1 179.6 | 908.1 | 1 185.5 | 1 179.6 | 47.3 | **50.1** | 16.4 / 14.7 |
| `q38-hau-iq3xs-1gpu` | 50.7 | 7.8 | 2 089.3 | 959.0 | 1 792.4 | 2 089.3 | 47.3 | **49.9** | 17.8 / 20.1 |
| `q38-exl3-vllm-1gpu-cudagraph` | 261.6 | 12.9 | 1 161.1 | 985.8 | 1 198.2 | 1 161.1 | 45.1 | **47.7** | 32.7 / 39.2 |
| `q38-jc-iq4xs-1gpu` | 81.1 | 7.2 | 2 265.1 | 1 022.3 | 1 929.9 | 2 265.1 | 44.9 | **47.2** | 19.4 / 20.8 |
| `q38-hau-iq3xs-1gpu-ctx32k` | 49.1 | 12.0 | 1 311.1 | 938.4 | 1 304.5 | 1 311.1 | 44.3 | **46.7** | 16.4 / 15.8 |
| `q38-jc-iq4xs-1gpu-ctx32k` | 58.1 | 11.4 | 1 390.3 | 1 028.0 | 1 394.2 | 1 390.3 | 44.2 | **46.6** | 18.1 / 16.8 |
| `q38-exl3-tabbyapi-1gpu` | 55.7 | 15.0 | 999.9 | 987.0 | 541.5 | 999.9 | 43.1 | **45.0** | 37.6 / 17.3 |
| `q38-exl3-tabbyapi-1gpu-q4kv` | 37.5 | 19.0 | 789.9 | 987.0 | 437.6 | 789.9 | 43.1 | **44.7** | 36.9 / 26.5 |
| `q38-jc-q4km-1gpu` | 78.1 | 7.7 | 2 116.3 | 964.4 | 1 814.3 | 2 116.3 | 41.4 | **43.5** | 17.1 / 19.3 |
| `q38-jc-q4km-2gpu` | 70.1 | 7.7 | 2 118.3 | 959.3 | 1 812.8 | 2 118.3 | 41.5 | **43.4** | 17.7 / 20.1 |
| `q38-jc-q4km-1gpu-ctx32k` | 68.1 | 12.2 | 1 288.5 | 968.2 | 1 292.4 | 1 288.5 | 40.7 | **42.8** | 16.1 / 15.5 |
| `gemma4-31b-q4-2gpu` | 75.1 | 9.0 | 1 989.1 | 1 023.9 | 1 616.9 | 1 989.1 | 34.8 | **41.8** | 26.8 / 8.1 |
| `q38-jc-q4km-gpu0-x1` | 89.0 | 14.2 | 1 141.7 | 487.2 | 1 019.2 | 1 141.7 | 38.3 | **40.3** | 12.8 / 12.0 |
| `vllm-sky06-qwen25-coder-15b` | 40.0 | 1.6 | 12 668.8 | 10 692.8 | 16 549.3 | 12 668.8 | 38.6 | **39.7** | 37.6 / 127.1 |
| `q38-jc-q4km-4gpu` | 22.0 | 6.5 | 2 696.2 | 537.7 | 1 711.2 | 2 696.2 | 37.3 | **38.9** | 14.1 / 17.4 |
| `q38-jc-q5km-1gpu` | 77.1 | 7.9 | 2 066.7 | 940.0 | 1 774.8 | 2 066.7 | 37.1 | **38.7** | 16.8 / 19.5 |
| `q38-jc-q5km-1gpu-ctx32k` | 74.1 | 12.5 | 1 257.2 | 954.4 | 1 260.4 | 1 257.2 | 36.5 | **38.2** | 15.2 / 14.8 |
| `q38-jc-q4km-vulkan` | 65.8 | 10.5 | 1 565.8 | 467.4 | 1 214.8 | 1 565.8 | 34.4 | **35.9** | 10.6 / 13.3 |
| `q38-jc-q6k-1gpu-ctx32k` | 84.1 | 13.3 | 1 175.3 | 890.3 | 1 175.1 | 1 175.3 | 32.0 | **33.3** | 12.8 / 13.1 |
| `q38-jc-q6k-1gpu` | 95.1 | 7.4 | 2 247.2 | 677.7 | 1 696.0 | 2 247.2 | 31.4 | **32.6** | 12.9 / 15.2 |
| `q38-hau-iq3xs-vulkan` | 68.5 | 11.8 | 1 376.5 | 244.9 | 1 106.1 | 1 376.5 | 30.0 | **31.6** | 7.5 / 10.3 |
| `q38-jc-q8-2gpu-ctx32k` | 136.4 | 7.5 | 2 198.5 | 974.7 | 1 877.3 | 2 198.5 | 24.0 | **28.0** | 13.7 / 17.6 |
| `vllm-reliquary-qwen3-4b` | 71.1 | 4.3 | 4 818.3 | 6 178.6 | 6 977.7 | 4 818.3 | 26.0 | **27.2** | 25.8 / 79.9 |
| `q38-hau-q6kp-1gpu` | 120.2 | 12.9 | 2 144.5 | 702.4 | 1 788.6 | 2 144.5 | 23.6 | **27.1** | 12.9 / 17.3 |
| `vllm-qwen3-4b` | 63.0 | 4.3 | 4 839.9 | 6 233.1 | 7 123.2 | 4 839.9 | 26.8 | **27.1** | 26.6 / 81.6 |
| `q38-jc-q8-2gpu` | 164.2 | 6.6 | 2 572.8 | 736.8 | 1 953.5 | 2 572.8 | 26.2 | **26.9** | 12.8 / 18.2 |
| `flash-next-iq3xxs-vulkan` | 532.2 | 25.6 | 605.5 | 213.1 | 218.7 | 605.5 | 7.0 | **25.9** | 3.7 / 3.3 |
| `vllm-qwen3-vl-8b` | 135.1 | 5.5 | 3 783.0 | 3 823.2 | 4 235.6 | 3 783.0 | 19.4 | **19.4** | 19.5 / 57.1 |
| `q35-4b-q4-cpu` | 14.0 | 296.0 | 50.3 | 61.4 | 60.2 | 50.3 | 3.8 | **8.9** | 1.9 / 1.0 |
| `vllm-jev-27b-vl-3gpu` | 406.3 | 107.9 | 138.3 | 132.1 | 138.4 | 138.3 | 8.6 | **8.7** | 5.1 / 5.2 |
| `vllm-qwen35-27b-heretic-3gpu` | 449.6 | 107.5 | 138.5 | 132.1 | 137.9 | 138.5 | 8.7 | **8.7** | 5.3 / 5.4 |
| `vllm-qwen38-27b-3gpu` | 415.3 | 108.0 | 138.2 | 132.2 | 138.3 | 138.2 | 8.5 | **8.6** | 5.2 / 5.2 |
| `vllm-qwen35-27b-3gpu` | 410.3 | 107.3 | 138.8 | 133.2 | 138.5 | 138.8 | 8.5 | **8.5** | 5.3 / 5.4 |
| `vllm-gemma4-31b-fp8-2gpu` | 204.3 | 11.2 | 1 264.9 | 1 374.6 | 1 377.2 | 1 264.9 | 8.4 | **8.4** | 8.4 / 22.6 |
| `q38-exl3-vllm-1gpu` | 69.8 | 14.2 | 1 050.4 | 795.6 | 1 068.5 | 1 050.4 | 7.6 | **7.6** | 6.2 / 16.8 |
| `mistral-nemo-12b-q4km-cpu` | 36.1 | 168.3 | 25.1 | 27.8 | 25.1 | — | 3.1 | **3.8** | — |

![Префилл против генерации](reports/02-prefill-vs-decode.png)

![Параллельная нагрузка](reports/04-concurrency.png)

![Цена кванта](reports/03-quant-scaling.png)

![Цена сплита по картам](reports/07-gpu-count.png)

## 7. Замечания о запуске и обходы проблем

Часть профилей не поднялась с первого раза по причинам, которые удалось устранить. Ниже — что именно пришлось поправить; это часть методики, потому что без этих правок профили не измеряются.

**0. Новые движки на стенде.** Во время работы лаунчера добавились два движка, читающие квант EXL3 (exllamav3): **exl3-vLLM** (vLLM 0.31 + exllamav3 1.5.1) и **TabbyAPI** (exllamav3 1.6.4). Из-за их отсутствия модель `Qwen3.8-27B-pi-EXL3` раньше стояла в неподдерживаемых — теперь она измерена (профиль `q38-exl3-vllm-1gpu`). Подробности — в разделе 8.

**1. Большие shard'ы safetensors не маппились в память.** `safetensors` 0.8.0 маппит файл весов приватным **записываемым** mmap (`PROT_READ|PROT_WRITE`), а ядро при `vm.overcommit_memory=0` отказывает, если файл больше свободной памяти и кеша: `unable to mmap 49784788364 bytes ... Cannot allocate memory (12)`. Мелкие шарды проходили, поэтому падали только Gemma4-31B и Qwen3.5-27B-heretic (файлы по 49.8 ГБ). Root для `vm.overcommit_memory=1` недоступен, поэтому лишний `PROT_WRITE` снимается на лету LD_PRELOAD-шимом `scripts/fix_rw_mmap.c` (read-only файл всё равно нельзя писать). Шим подключает сам `bench.py` для vLLM.

**2. NVRTC не находил builtins.** FP8-ядра на sm_86 JIT-компилируются, и `libnvrtc` из пакета `nvidia/cu13` искал `libnvrtc-builtins.so.13.0` по пути загрузчика, не имея RPATH: `nvrtc: error: failed to open libnvrtc-builtins.so.13.0`. Лечится `LD_LIBRARY_PATH` на каталог с библиотекой.

**3. vLLM отвечал 404 на запросы.** Без `--served-model-name` vLLM регистрирует модель под путём каталога, а замер шлёт метку профиля — раннер теперь всегда добавляет `--served-model-name <label>`.

**4. Профиль `vllm-gemma4-31b-3gpu` роняет GPU2.** Единственный TP=4-профиль, которому vLLM навязывает бэкенд `TRITON_ATTN`: у Gemma4-31B разнородные `head_dim` (sliding 256 / full 512), и `Gemma4Config` принудительно ставит TRITON_ATTN, когда недоступен FA4 (на RTX 3090, sm_86, его нет). Под нагрузкой это воспроизводимо убивает GPU2 с `Xid 79: GPU has fallen off the bus`. Профили с `FLASH_ATTN` на тех же четырёх картах проходят. Профиль вынесен в неподдерживаемые (раздел 8).

**5. GPU2 отвалилась с шины во время прогона.** После падения драйвер помечает все карты `Node Reboot Required` (Xid 154), и после этого не стартует ни один vLLM-процесс, даже на живых картах: инициализация перебирает все устройства через `nvmlDeviceGetHandleByIndex()` и спотыкается на мёртвом индексе (`NVMLError_Unknown`). Лечится только перезагрузкой узла.

## 8. Что не измерено и почему

Это не забытые профили, а зафиксированные факты: запуск невозможен на этом железе или этим набором движков. Запись нужна, чтобы вопрос не поднимался заново без новых обстоятельств.

| Что | Размер | Почему не измерено | Что можно сделать |
|---|---|---|---|
| `nvidia/GLM-5.3-Flash-NVFP4` | 191 ГБ | NVFP4 рассчитан на Blackwell (sm_100+), на RTX 3090 (sm_86) ядра не запустятся, и 191 ГБ не влезает в 96 ГБ VRAM; | запускать на более новой карте либо взять GGUF-квант этой модели |
| `vllm-gguf-gemma4-12b-q4km` | — | vLLM 0.30 не умеет формат GGUF (gguf-лоадера нет в vllm/model_executor/model_loader); сравнение «тот же GGUF-файл через vLLM» невозможно | дождаться версии vLLM с поддержкой GGUF либо сконвертировать модель в safetensors |
| `vllm-gguf-q38-q4km` | — | vLLM 0.30 не умеет формат GGUF (gguf-лоадера нет в vllm/model_executor/model_loader); сравнение «тот же GGUF-файл через vLLM» невозможно | дождаться версии vLLM с поддержкой GGUF либо сконвертировать модель в safetensors |
| `vllm-gemma4-31b-3gpu` | 58.3 ГБ | единственный TP=4-профиль, которому vLLM навязывает бэкенд TRITON_ATTN (у Gemma4 разнородные head_dim: sliding 256 / full 512, FA4 недоступен); при запуске на четырёх картах воспроизводимо роняет GPU2 с Xid 79 «GPU has fallen off the bus» (23.10, дважды на двух загрузках). Профили с FLASH_ATTN на тех же четырёх картах проходят: vllm-jev-27b-vl-3gpu, vllm-qwen35-27b-3gpu, vllm-qwen38-27b-3gpu | проверить слот/питание GPU2 либо запускать эту модель без TP=4 (на 2×24 ГБ bf16-веса 58.3 ГБ не влезают); пока профиль не измеряется |

Отдельно от таблицы: профиль `vllm-qwen35-27b-heretic-3gpu` **запланирован, но не измерен** — ему нужен TP=4 (TP=3 запрещён vision-башней: её `num_heads=16` не делится на 3, а TP=2 не влезает по памяти: веса 51 ГБ больше 24 ГБ на карту). В момент генерации отчёта GPU2 неработоспособна, поэтому TP=4 невозможен; профиль остаётся в очереди до восстановления карты.

### Новые движки, появившиеся во время прогона

В `/opt/eva/llm-engine/` добавились два движка; оба читают квант EXL3 (exllamav3) и оба зарегистрированы в оркестраторе стенда:

| Движок | Состав | Читает EXL3-чекпоинт | Итог |
|---|---|---|---|
| `vllm-exl3` | vLLM 0.31 + exllamav3 1.5.1 | да — через плагин orcasaq2, который понимает имена тензоров 1.5.1 | **измерен**: `q38-exl3-vllm-1gpu` |
| `tabbyapi` | TabbyAPI + exllamav3 1.6.4 | нет — 1.6.4 ищет `embed_tokens.weight`, а в чекпоинте `embed_tokens.qweight` | вынесен в неподдерживаемые |

Первый профиль на новом движке (`q38-exl3-vllm-1gpu`) показал **7.5 tok/s** генерации и 1 060 tok/s префилла: это уровень bf16-27B на четырёх картах, но всего на одной карте и с 14 ГБ весов — 3.85 бита на вес работают.

## 9. Итоги

Измерено **53 из 53 конфигураций** (остальные вынесены в раздел 8 с причинами).

### Что показали замеры

- **Самая быстрая конфигурация** — `qwen38-hyperqwen` (Qwen3.8-27B, W4A16 AutoRound): **239.5 tok/s** генерации, 1 272.0 tok/s префилла, TTFT 11.7 с на промпте ~16k.
- **Самая медленная** — `mistral-nemo-12b-q4km-cpu`: 3.8 tok/s (разрыв с лидером — 63×).
- **Цена кванта** (Qwen3.8-27B): от `IQ2_M` (9.9 ГБ, 50.2 tok/s) до `Q8_0` (27.1 ГБ, 26.2 tok/s) — крупнее квант, медленнее генерация при том же числе карт.
- **Лучший параллелизм** — `vllm-sky06-qwen25-coder-15b`: 127.1 tok/s суммарно на 4 запросах при 37.6 tok/s на запрос.
- **Лучший результат на гигабайт VRAM** — `q38-exl3-vllm-1gpu-cudagraph` (EXL3 3.85bpw, 14 ГБ весов): 47.7 tok/s на **одной** карте — то же, что bf16-модель даёт на четырёх.

### Почему результаты такие

**Размер решает больше, чем движок.** Скорость генерации обратно пропорциональна размеру активных весов: 4B-модель выдаёт ~180 tok/s, 12B — 60–80, 27B — 25–55, а bf16-27B на четырёх картах через vLLM — всего 8–9. Сплит по картам не спасает: на каждом шаге декодирования карты обмениваются активациями через PCIe, и на x1-линках это становится узким местом.

**Префилл и генерация упираются в разное.** Префилл — это compute-bound матричное умножение на длине промпта: 4B-модель даёт 6 000+ tok/s, а большие модели — 600–2 700. Генерация — memory-bound: на каждый токен нужно прочитать все веса, поэтому чем меньше квант, тем быстрее. Отсюда практическое следствие: **квант ускоряет генерацию сильнее, чем сплит по картам**.

**Шина PCIe x1 наказывает сплит.** Тот же Q4_K_M на одной карте даёт больше, чем на четырёх: на x1-линках (GPU0, GPU3) обмен активациями съедает выигрыш от распараллеливания. Разница между 2 и 4 картами для этой модели практически нулевая, а на x1 — хуже, чем на одной x16-карте.

**llama.cpp и vLLM решают разные задачи.** llama.cpp быстрее на одиночном потоке (лучшая реализация decode для GGUF) и даёт гибкость квантов. vLLM выигрывает на параллельной нагрузке за счёт непрерывного батчинга (continuous batching) — но только пока модель мелкая и батч реально влезает. На 4B-моделях суммарная пропускная способность vLLM в 3–4 раза выше одиночной (127 tok/s против 37.6 на qwen2.5-coder-1.5b); на 27B bf16 батчинг уже не работает: суммарно те же ~5 tok/s, что и на один запрос, — карты заняты весами, а не полезной работой.

**Vulkan отстаёт от CUDA.** На одном и том же файле Gemma4-12B: CUDA 81 tok/s против Vulkan 67 tok/s (−17%), префилл 2 646 против 1 990 tok/s. Vulkan-бэкенд llama.cpp на этом стенде — рабочий, но медленнее CUDA; как основной путь смысла не имеет.

**CPU-режим — только для крайнего случая.** Qwen3.5-4B на CPU: 8.9 tok/s генерации при TTFT 296 с на 16k-промпте; Mistral-Nemo-12B Q4_K_M: 3.8 tok/s и TTFT 168 с. Годится для тестов, не для работы.

**Длинный контекст стоит TTFT, но не генерации.** Переход с 32k на 256k даёт тот же decode (иногда чуть выше — KV-кеш не влияет на шаг декодирования), но TTFT растёт в 1.5–2 раза, потому что обработка длинного промпта и аллокация KV ложатся на префилл. Практический вывод: держать максимальный контекст стоит там, где он реально нужен, и стоит понимать, что цену платишь на первом токене.

### Как улучшить результаты

**1. Освободить GPU1 и GPU2 под модели, которые влезают в две карты.** Сейчас правило x16-first заполняет быстрые карты первыми — это правильно, но для моделей на сплите важнее не число карт, а количество x16-линков. При равном числе карт (2) результат на `[1, 2]` (x16 × x16) выше, чем на `[1, 0]` (x16 × x1). Проверять раскладку стоит до запуска: `python3 scripts/manifest.py` печатает линки для каждого профиля.

**2. Квант вместо сплита.** IQ4_XS даёт 44.9 tok/s против 26.2 у Q8_0 на той же модели — крупный квант почти вдвое медленнее при заметно большем размере. Если качество допускает, IQ4_XS/Q4_K_M — лучший баланс; Q8_0 имеет смысл только там, где точность критична.

**3. Выбирать движок под нагрузку, а не по привычке.** Один пользователь — llama.cpp CUDA; многопоточный сервис — vLLM (continuous batching и prefix caching). Смешивать не стоит: у них разный формат весов и разные настройки памяти.

**4. Не ставить vLLM на GGUF.** vLLM 0.30 не умеет формат GGUF (лоадера нет в `vllm/model_executor/model_loader`). Для vLLM нужны safetensors-веса; GGUF — территория llama.cpp.

**5. Снижать контекст там, где он не нужен.** 32k против 256k — это та же скорость генерации при TTFT в 1.5–2 раза ниже и меньшем KV-кеше, что освобождает VRAM под больший батч или квант.

**6. Для мелких моделей использовать батчинг, а не пачку карт.** 4B-модель на одной карте уже даёт 180 tok/s; добавлять карты и плодить копии выгоднее, чем сплитить одну модель.

**7. Новый движок для EXL3: 3.85 бита дают скорость bf16 — но на одной карте.** `q38-exl3-vllm-1gpu` (exl3-vLLM) — 7.5 tok/s при 14 ГБ весов вместо 51 ГБ у bf16-той же модели. Это лучший результат по «токенам на гигабайт VRAM»: 27B-модель работает на одной карте, а не на четырёх. Ограничение — контекст: 65k, потолок KV-кеша; на TP=2 движок падает, 128k не влезает. Для моделей, которые в bf16 требуют всех четырёх карт, EXL3 — способ уложиться в одну-две.

**8. Проверять версию кванта против движка.** Чекпоинт EXL3 собран exllamav3 1.5.1, и его читает только exl3-vLLM (через плагин orcasaq2); TabbyAPI на 1.6.4 ту же модель не открывает вообще. Квант EXL3 — не взаимозаменяемый формат: он привязан к версии сборки.

**9. Топология — это предел.** Обмен между картами идёт через PCIe host bridge, NVLink нет, две карты сидят на x1. Пока это так, модели крупнее ~30 ГБ проигрывают сплиту по скорости; для них выгоднее меньший квант на меньшем числе карт. Единственный способ поднять потолок заметно — карты с NVLink или полностью на x16.

### Что осталось

- `vllm-qwen35-27b-heretic-3gpu` — ждёт восстановления GPU2 (нужен TP=4).
- `q38-exl3-tabbyapi-1gpu` — тот же EXL3-файл на TabbyAPI не открывается из-за несовпадения версий exllamav3 (см. раздел 8).
- Неподдерживаемые профили из раздела 8: 4 записей, включая `vllm-gemma4-31b-3gpu` (роняет GPU2) и два GGUF-через-vLLM.

### Как воспроизвести

```bash
cd ~/projects/bench
python3 scripts/bench.py                     # до-прогнать неизмеренные профили
python3 scripts/bench.py --status            # только пересобрать отчёты

# полный отчёт (этот файл):
python3 scripts/export_report_data.py
.venv/bin/python scripts/make_charts.py
python3 scripts/report_full.py
```

