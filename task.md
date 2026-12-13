# Профили бенчмарка: что и зачем тестируется

Паспорт прогона: каждый профиль — отдельный запуск движка со своим набором 
параметров. Результаты — в [bench.md](bench.md), собираются из тех же данных 
(`scripts/manifest.py` → `manifest.json` → `scripts/report.py` и эта страница).

Запуск и продолжение прогона — одна команда, она же пишет логи и оба отчёта:

```bash
python3 scripts/bench.py            # прогнать всё, что ещё не измерено
python3 scripts/bench.py --only q38-jc-q4km-gpu0-x1,q38-jc-q4km-1gpu
python3 scripts/bench.py --force q38-jc-q4km-1gpu   # перезапустить профиль
python3 scripts/bench.py --status   # ничего не запускать, только отчёты
```

Всего профилей: **53**, измерено: **53**, ожидает: **0**.

## Сводка по группам

| Группа | Профилей | Измерено | Что проверяет |
|---|---|---|---|
| Параметры запуска | 5 | 5 | Влияние опций движка: Flash Attention, тип KV-кеша, размер батча, число слотов |
| Кросс-движок | 4 | 4 | Один и тот же файл модели на другом движке — сколько стоит сам движок, а не железо |
| Модели | 4 | 4 | Разные модели, размеры и архитектуры (dense против MoE) на одном и том же железе |
| Движки | 22 | 22 | Одна модель на разных бэкендах: llama.cpp CUDA/Vulkan/CPU и vLLM |
| Квант | 8 | 8 | Сколько стоит качество: как квант меняет скорость генерации, префилл, память и загрузку |
| Карта и шина | 3 | 3 | Влияние железа: одна линия PCIe против шестнадцати, сплит модели по 1/2/4 картам |
| Историческая точка (32k) | 7 | 7 | Замеры до перехода на максимальный контекст: база, с которой сравнивается цена длинного контекста |

## План прогона по этапам

Этапы идут от дешёвого и показательного к рискованному: провал позднего этапа (например vLLM не поднимет bf16-модель) не задерживает остальные замеры. Внутри этапа профили идут в порядке манифеста.

Порядок двойной: сначала все цензурированные профили по этапам, затем все нецензурированные (uncensored / heretic / abliterated) — тоже по этапам. Так рабочая половина отчёта собирается целиком, даже если запуск прервётся на второй половине.

Нумерация этапов ниже — внутри каждого прохода, а не по всему списку.

| Этап | Группа | Профилей | Готово | Что даёт |
|---|---|---|---|---|
| 1 | Параметры запуска | 5 | 5 | Дешёвые профили (4B): быстро проверяют, работает ли вообще методика и виден ли эффект опций |
| 2 | Кросс-движок | 4 | 4 | Один файл на другом движке — самое ценное сравнение, и оно не требует новых согласований параметров |
| 3 | Квант | 8 | 8 | Основная линия: как квант меняет скорость при максимальном контексте |
| 4 | Карта и шина | 3 | 3 | Тот же файл на разном числе карт: цена PCIe x1 и сплита |
| 5 | Модели | 4 | 4 | Разные модели и архитектуры при максимальном контексте |
| 6 | Движки | 22 | 22 | vLLM, в том числе bf16 на четырёх картах и GGUF через vLLM — самые рискованные запуски |
| 7 | Историческая точка (32k) | 7 | 7 | Уже измерено до перехода на максимальный контекст; служит базой сравнения |

**Порядок:** нецензурированные модели (uncensored / heretic / abliterated) вынесены в самый конец очереди — их 25 из 53. Внутри остальных порядок по этапам. Исторические точки уже измерены и не перезамеряются.

Ориентация по времени: загрузка модели на карты — от 40 с (малый квант) до 2 мин (крупный GGUF и safetensors), замер одного профиля — около 3–4 мин; vLLM на bf16-моделях заметно дольше. Один профиль целиком — примерно 5 минут, весь остаток очереди — ориентировочно 3 часа машинного времени без присмотра.

## Чеклист прогона (продолжение после выключения питания)

Состояние прогона живёт в `results/<label>.json`, а не в памяти процесса: готовым считается профиль, у которого в файле есть замеренные запросы. Оборванный на середине профиль результата не оставляет и просто попадёт в прогон заново.

Продолжить после включения машины:

```bash
cd ~/projects/bench
python3 scripts/bench.py      # поднимет только те профили, у которых нет результата
```

Проверить, что после обрыва ничего не осталось висеть (юниты моделей и занятая VRAM):

```bash
systemctl --user list-units 'bench-*' --all
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
python3 scripts/bench.py --force <label>   # перезапустить один профиль заново
```

**Параметры запуска**

- [x] `q35-4b-q4-batch-4096` — Q4_0, Qwen3.5-4B-super-coder, llamacpp, карты [1], контекст 256k — **измерен** — decode 178.2 tok/s
- [x] `q35-4b-q4-default` — Q4_0, Qwen3.5-4B-super-coder, llamacpp, карты [1], контекст 256k — **измерен** — decode 179.9 tok/s
- [x] `q35-4b-q4-fa-off` — Q4_0, Qwen3.5-4B-super-coder, llamacpp, карты [1], контекст 256k — **измерен** — decode 174.1 tok/s
- [x] `q35-4b-q4-kv-f16` — Q4_0, Qwen3.5-4B-super-coder, llamacpp, карты [1], контекст 256k — **измерен** — decode 179.0 tok/s
- [x] `q35-4b-q4-parallel-4` — Q4_0, Qwen3.5-4B-super-coder, llamacpp, карты [1], контекст 256k — **измерен** — decode 179.2 tok/s

**Кросс-движок**

- [x] `flash-next-iq3xxs-vulkan` — IQ3_XXS, Qwen3.8-Flash-Next, llamacpp-vulkan, карты [0, 1, 2, 3], контекст 32k — **измерен** — decode 25.9 tok/s
- [x] `gemma4-12b-q4km-vulkan` — Q4_K_M, Gemma4-12B-QAT, llamacpp-vulkan, карты [1], контекст 128k — **измерен** — decode 68.9 tok/s (uncensored, в конце очереди)
- [x] `mistral-nemo-12b-q4km-cpu` — Q4_K_M, Mistral-Nemo-12B, llamacpp-cpu, карты CPU, контекст 8k — **измерен** — decode 3.8 tok/s (uncensored, в конце очереди)
- [x] `q38-hau-iq3xs-vulkan` — IQ3_XS, Qwen3.8-27B-Uncensored HauhauCS Aggressive, llamacpp-vulkan, карты [1, 2], контекст 256k — **измерен** — decode 31.6 tok/s (uncensored, в конце очереди)

**Модели**

- [x] `flash-next-iq3xxs-4gpu` — IQ3_XXS, Qwen3.8-Flash-Next, llamacpp, карты [1, 2, 0, 3], контекст 32k — **измерен** — decode 56.0 tok/s
- [x] `gemma4-31b-q4-2gpu` — UD-Q4_K_XL, Gemma4-31B-it, llamacpp, карты [1, 2], контекст 256k — **измерен** — decode 41.8 tok/s
- [x] `gemma4-12b-q4km` — Q4_K_M, Gemma4-12B-QAT, llamacpp, карты [1], контекст 128k — **измерен** — decode 83.2 tok/s (uncensored, в конце очереди)
- [x] `mistral-nemo-12b-q8` — Q8_0, Mistral-Nemo-12B, llamacpp, карты [1, 2], контекст 128k — **измерен** — decode 62.0 tok/s (uncensored, в конце очереди)

**Движки**

- [x] `q35-4b-q4-cpu` — Q4_0, Qwen3.5-4B-super-coder, llamacpp-cpu, карты CPU, контекст 32k — **измерен** — decode 8.9 tok/s
- [x] `vllm-gemma4-31b-fp8-2gpu` — FP8, Gemma4-31B-it, vllm, карты [1, 2], контекст 64k — **измерен** — decode 8.4 tok/s
- [x] `vllm-jev-27b-vl-3gpu` — bf16, JEV-27B-VL, vllm, карты [1, 2, 0, 3], контекст 256k — **измерен** — decode 8.7 tok/s
- [x] `vllm-qwen3-4b` — bf16, Qwen3-4B, vllm, карты [1], контекст 40k — **измерен** — decode 27.1 tok/s
- [x] `vllm-qwen3-vl-8b` — bf16, Qwen3-VL-8B-Instruct, vllm, карты [1, 2], контекст 128k — **измерен** — decode 19.4 tok/s
- [x] `vllm-qwen35-27b-3gpu` — bf16, Qwen3.5-27B, vllm, карты [1, 2, 0, 3], контекст 256k — **измерен** — decode 8.5 tok/s
- [x] `vllm-qwen38-27b-3gpu` — bf16, Qwen3.8-27B (bf16), vllm, карты [1, 2, 0, 3], контекст 256k — **измерен** — decode 8.6 tok/s
- [x] `vllm-reliquary-qwen3-4b` — bf16, qwen3-4b-base-dapo-v4, vllm, карты [1], контекст 32k — **измерен** — decode 27.2 tok/s
- [x] `vllm-sky06-qwen25-coder-15b` — bf16, qwen2.5-coder-1.5b-agentic-sft, vllm, карты [1], контекст 32k — **измерен** — decode 39.7 tok/s
- [x] `q38-jc-q4km-vulkan` — Q4_K_M, Qwen3.8-27B-Uncensored, llamacpp-vulkan, карты [1, 2], контекст 256k — **измерен** — decode 35.9 tok/s (uncensored, в конце очереди)
- [x] `vllm-qwen35-27b-heretic-3gpu` — bf16, Qwen3.5-27B-heretic, vllm, карты [1, 2, 0, 3], контекст 128k — **измерен** — decode 8.7 tok/s (uncensored, в конце очереди)
- [x] `q38-exl3-vllm-1gpu` — EXL3 3.85bpw, Qwen3.8-27B-pi-EXL3, vllm-exl3, карты [1], контекст 64k — **измерен** — decode 7.6 tok/s
- [x] `q38-exl3-vllm-1gpu-cudagraph` — EXL3 3.85bpw, Qwen3.8-27B-pi-EXL3, vllm-exl3, карты [1], контекст 64k — **измерен** — decode 47.7 tok/s
- [x] `q38-exl3-tabbyapi-1gpu` — EXL3 3.85bpw, Qwen3.8-27B-pi-EXL3, tabbyapi, карты [1], контекст 64k — **измерен** — decode 45.0 tok/s
- [x] `q38-exl3-tabbyapi-2gpu` — EXL3 3.85bpw, Qwen3.8-27B-pi-EXL3, tabbyapi, карты [1, 2], контекст 256k — **измерен** — decode 57.8 tok/s
- [x] `q38-exl3-tabbyapi-1gpu-q4kv` — EXL3 3.85bpw, Qwen3.8-27B-pi-EXL3, tabbyapi, карты [1], контекст 256k — **измерен** — decode 44.7 tok/s
- [x] `qwen38-hyperqwen` — W4A16 AutoRound, Qwen3.8-27B, hyperqwen, карты [2], контекст 64k — **измерен** — decode 239.5 tok/s
- [x] `qwen38-vllm-ultrafast` — int4 AutoRound, Qwen3.8-27B, vllm-club3090, карты [1, 2], контекст 256k — **измерен** — decode 190.8 tok/s
- [x] `qwen38-sgl-superfast` — int4 AutoRound, Qwen3.8-27B, sglang, карты [1, 2], контекст 256k — **измерен** — decode 164.0 tok/s
- [x] `qwen38-vllm-fast` — int4 AutoRound, Qwen3.8-27B, vllm-club3090, карты [1, 2], контекст 256k — **измерен** — decode 132.2 tok/s
- [x] `qwen38-vllm-ultramax` — FP8, Qwen3.8-27B, vllm-club3090, карты [1, 2], контекст 256k — **измерен** — decode 140.0 tok/s
- [x] `qwen38-sgl-fast` — int4 AutoRound, Qwen3.8-27B, sglang, карты [1, 2], контекст 256k — **измерен** — decode 118.7 tok/s

**Квант**

- [x] `q38-hau-iq3xs-1gpu` — IQ3_XS, Qwen3.8-27B-Uncensored HauhauCS Aggressive, llamacpp, карты [1, 2], контекст 256k — **измерен** — decode 49.9 tok/s (uncensored, в конце очереди)
- [x] `q38-hau-q6kp-1gpu` — Q6_K_P, Qwen3.8-27B-Uncensored HauhauCS Aggressive, llamacpp, карты [1, 2, 0], контекст 256k — **измерен** — decode 27.1 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-iq2m-1gpu` — IQ2_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2], контекст 256k — **измерен** — decode 53.1 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-iq4xs-1gpu` — IQ4_XS, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2], контекст 256k — **измерен** — decode 47.2 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-q4km-1gpu` — Q4_K_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2], контекст 256k — **измерен** — decode 43.5 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-q5km-1gpu` — Q5_K_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2], контекст 256k — **измерен** — decode 38.7 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-q6k-1gpu` — Q6_K, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2, 0], контекст 256k — **измерен** — decode 32.6 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-q8-2gpu` — Q8_0, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2, 0], контекст 256k — **измерен** — decode 26.9 tok/s (uncensored, в конце очереди)

**Карта и шина**

- [x] `q38-jc-q4km-2gpu` — Q4_K_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2], контекст 256k — **измерен** — decode 43.4 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-q4km-4gpu` — Q4_K_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2, 0, 3], контекст 256k — **измерен** — decode 38.9 tok/s (uncensored, в конце очереди)
- [x] `q38-jc-q4km-gpu0-x1` — Q4_K_M, Qwen3.8-27B-Uncensored, llamacpp, карты [0], контекст 32k — **измерен** — decode 40.3 tok/s (uncensored, в конце очереди)

**Историческая точка (32k)**

- [x] `q38-hau-iq3xs-1gpu-ctx32k` — IQ3_XS, Qwen3.8-27B-Uncensored HauhauCS Aggressive, llamacpp, карты [1], контекст 32k — **измерен** — decode 46.7 tok/s (историческая точка, не перезамеряется, uncensored, в конце очереди)
- [x] `q38-jc-iq2m-1gpu-ctx32k` — IQ2_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1], контекст 32k — **измерен** — decode 50.1 tok/s (историческая точка, не перезамеряется, uncensored, в конце очереди)
- [x] `q38-jc-iq4xs-1gpu-ctx32k` — IQ4_XS, Qwen3.8-27B-Uncensored, llamacpp, карты [1], контекст 32k — **измерен** — decode 46.6 tok/s (историческая точка, не перезамеряется, uncensored, в конце очереди)
- [x] `q38-jc-q4km-1gpu-ctx32k` — Q4_K_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1], контекст 32k — **измерен** — decode 42.8 tok/s (историческая точка, не перезамеряется, uncensored, в конце очереди)
- [x] `q38-jc-q5km-1gpu-ctx32k` — Q5_K_M, Qwen3.8-27B-Uncensored, llamacpp, карты [1], контекст 32k — **измерен** — decode 38.2 tok/s (историческая точка, не перезамеряется, uncensored, в конце очереди)
- [x] `q38-jc-q6k-1gpu-ctx32k` — Q6_K, Qwen3.8-27B-Uncensored, llamacpp, карты [1], контекст 32k — **измерен** — decode 33.3 tok/s (историческая точка, не перезамеряется, uncensored, в конце очереди)
- [x] `q38-jc-q8-2gpu-ctx32k` — Q8_0, Qwen3.8-27B-Uncensored, llamacpp, карты [1, 2], контекст 32k — **измерен** — decode 28.0 tok/s (историческая точка, не перезамеряется, uncensored, в конце очереди)

## Модели лаунчера, которые стенд не может запустить

Это не забытые профили, а зафиксированный факт: запуск невозможен на этом железе или этим набором движков. Ценность записи — вопрос не поднимается заново без новых обстоятельств (другая карта, другой движок).

- `nvidia/GLM-5.3-Flash-NVFP4` (191 ГБ) — NVFP4 рассчитан на Blackwell (sm_100+), на RTX 3090 (sm_86) ядра не запустятся, и 191 ГБ не влезает в 96 ГБ VRAM; **Что можно сделать:** запускать на более новой карте либо взять GGUF-квант этой модели.
- `vllm-gguf-gemma4-12b-q4km` (—) — vLLM 0.30 не умеет формат GGUF (gguf-лоадера нет в vllm/model_executor/model_loader); сравнение «тот же GGUF-файл через vLLM» невозможно **Что можно сделать:** дождаться версии vLLM с поддержкой GGUF либо сконвертировать модель в safetensors.
- `vllm-gguf-q38-q4km` (—) — vLLM 0.30 не умеет формат GGUF (gguf-лоадера нет в vllm/model_executor/model_loader); сравнение «тот же GGUF-файл через vLLM» невозможно **Что можно сделать:** дождаться версии vLLM с поддержкой GGUF либо сконвертировать модель в safetensors.
- `vllm-gemma4-31b-3gpu` (58.3 ГБ) — единственный TP=4-профиль, которому vLLM навязывает бэкенд TRITON_ATTN (у Gemma4 разнородные head_dim: sliding 256 / full 512, FA4 недоступен); при запуске на четырёх картах воспроизводимо роняет GPU2 с Xid 79 «GPU has fallen off the bus» (23.10, дважды на двух загрузках). Профили с FLASH_ATTN на тех же четырёх картах проходят: vllm-jev-27b-vl-3gpu, vllm-qwen35-27b-3gpu, vllm-qwen38-27b-3gpu **Что можно сделать:** проверить слот/питание GPU2 либо запускать эту модель без TP=4 (на 2×24 ГБ bf16-веса 58.3 ГБ не влезают); пока профиль не измеряется.

## Параметры запуска

Влияние опций движка: Flash Attention, тип KV-кеша, размер батча, число слотов

### `q35-4b-q4-batch-4096` — Qwen3.5-4B-super-coder

- **Зачем:** Крупный батч — влияние на префилл
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf`
- **Данные профиля:** весов на диске 2.4 ГБ, квант Q4_0, тип dense, контекст 256k, вариант: batch 4096/1024
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -b 4096 -ub 1024``
- **Состояние:** измерен: decode **178.2** tok/s  префилл 6 464.3 tok/s  загрузка 13.03 с  пик VRAM 11781 MiB

### `q35-4b-q4-default` — Qwen3.5-4B-super-coder

- **Зачем:** Опорная точка для дешёвой модели: она помещается на карту целиком
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf`
- **Данные профиля:** весов на диске 2.4 ГБ, квант Q4_0, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **179.9** tok/s  префилл 6 326.8 tok/s  загрузка 3.01 с  пик VRAM 11461 MiB

### `q35-4b-q4-fa-off` — Qwen3.5-4B-super-coder

- **Зачем:** Flash Attention выключен — цена отключения
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf`
- **Данные профиля:** весов на диске 2.4 ГБ, квант Q4_0, тип dense, контекст 256k, вариант: flash-attn off
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa off -a bench``
- **Состояние:** измерен: decode **174.1** tok/s  префилл 5 844.2 tok/s  загрузка 3.01 с  пик VRAM 20127 MiB

### `q35-4b-q4-kv-f16` — Qwen3.5-4B-super-coder

- **Зачем:** KV-кеш без квантования — точность против памяти
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf`
- **Данные профиля:** весов на диске 2.4 ГБ, квант Q4_0, тип dense, контекст 256k, вариант: KV cache f16
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ctk f16 -ctv f16``
- **Состояние:** измерен: decode **179.0** tok/s  префилл 6 327.9 tok/s  загрузка 3.01 с  пик VRAM 11461 MiB

### `q35-4b-q4-parallel-4` — Qwen3.5-4B-super-coder

- **Зачем:** Четыре слота сервера — поведение под параллельной нагрузкой
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf`
- **Данные профиля:** весов на диске 2.4 ГБ, квант Q4_0, тип dense, контекст 256k, вариант: -np 4
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -np 4``
- **Состояние:** измерен: decode **179.2** tok/s  префилл 6 315.2 tok/s  загрузка 3.01 с  пик VRAM 11269 MiB

## Кросс-движок

Один и тот же файл модели на другом движке — сколько стоит сам движок, а не железо

### `flash-next-iq3xxs-vulkan` — Qwen3.8-Flash-Next

- **Зачем:** MoE-модель на Vulkan: проверка разреженных весов на не-CUDA бэкенде
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Данные профиля:** весов на диске 43.8 ГБ, квант IQ3_XXS, тип MoE, контекст 32k
- **Движок:** llamacpp-vulkan, карты: GPU0 (PCIe x1), GPU1 (PCIe x16), GPU2 (PCIe x16), GPU3 (PCIe x1)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench -ts 1,1,1,1 --device Vulkan0,Vulkan1,Vulkan2,Vulkan3``
- **Состояние:** измерен: decode **25.9** tok/s  префилл 605.5 tok/s  загрузка 532.22 с  пик VRAM 49257 MiB

### `gemma4-12b-q4km-vulkan` — Gemma4-12B-QAT

- **Зачем:** Gemma4-12B на Vulkan — третий бэкенд на среднем размере
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 6.9 ГБ, квант Q4_K_M, тип dense, контекст 128k
- **Движок:** llamacpp-vulkan, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 131072 -ngl 999 -fa on -a bench --device Vulkan0``
- **Состояние:** измерен: decode **68.9** tok/s  префилл 2 213.0 tok/s  загрузка 42.06 с  пик VRAM 11322 MiB

### `mistral-nemo-12b-q4km-cpu` — Mistral-Nemo-12B

- **Зачем:** Тот же класс модели на CPU: сколько именно даёт карта
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/mradermacher/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC-GGUF/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC.Q4_K_M.gguf`
- **Данные профиля:** весов на диске 7.0 ГБ, квант Q4_K_M, тип dense, контекст 8k
- **Движок:** llamacpp-cpu, карты: CPU-бэкенд
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cpu/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 8192 -ngl 0 -a bench``
- **Состояние:** измерен: decode **3.8** tok/s  префилл 27.8 tok/s  загрузка 36.07 с  пик VRAM 14210 MiB

### `q38-hau-iq3xs-vulkan` — Qwen3.8-27B-Uncensored HauhauCS Aggressive

- **Зачем:** Квант IQ3_XS на Vulkan вместо CUDA: второй бэкенд на другом файле
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf`
- **Данные профиля:** весов на диске 11.3 ГБ, квант IQ3_XS, тип dense, контекст 256k
- **Движок:** llamacpp-vulkan, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench --device Vulkan0,Vulkan1``
- **Состояние:** измерен: decode **31.6** tok/s  префилл 1 376.5 tok/s  загрузка 68.48 с  пик VRAM 53409 MiB

## Модели

Разные модели, размеры и архитектуры (dense против MoE) на одном и том же железе

### `flash-next-iq3xxs-4gpu` — Qwen3.8-Flash-Next

- **Зачем:** MoE-модель: активных параметров мало, весов много — проверка влияния разреженности
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Данные профиля:** весов на диске 43.8 ГБ, квант IQ3_XXS, тип MoE, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1), GPU3 (PCIe x1)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench -ts 1,1,1,1``
- **Состояние:** измерен: decode **56.0** tok/s  префилл 646.2 tok/s  загрузка 473.05 с  пик VRAM 49658 MiB

### `gemma4-31b-q4-2gpu` — Gemma4-31B-it

- **Зачем:** 31B в одну карту не влезает — сплит и цена этого
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/unsloth/gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`
- **Данные профиля:** весов на диске 16.1 ГБ, квант UD-Q4_K_XL, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **41.8** tok/s  префилл 1 989.1 tok/s  загрузка 75.11 с  пик VRAM 43704 MiB

### `gemma4-12b-q4km` — Gemma4-12B-QAT

- **Зачем:** Gemma4-12B: другая архитектура и размер
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 6.9 ГБ, квант Q4_K_M, тип dense, контекст 128k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 131072 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **83.2** tok/s  префилл 2 646.1 tok/s  загрузка 30.05 с  пик VRAM 11101 MiB

### `mistral-nemo-12b-q8` — Mistral-Nemo-12B

- **Зачем:** Другая архитектура (llama) в тяжёлом кванте; контекст 128k — максимум модели, 256k не влезает в VRAM (KV 40 ГБ)
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/mradermacher/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC-GGUF/Mistral-Nemo-2407-12B-Thinking-Claude-Gemini-GPT5.2-Uncensored-HERETIC.Q8_0.gguf`
- **Данные профиля:** весов на диске 12.1 ГБ, квант Q8_0, тип dense, контекст 128k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 131072 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **62.0** tok/s  префилл 6 132.6 tok/s  загрузка 50.57 с  пик VRAM 57017 MiB

## Движки

Одна модель на разных бэкендах: llama.cpp CUDA/Vulkan/CPU и vLLM

### `q35-4b-q4-cpu` — Qwen3.5-4B-super-coder

- **Зачем:** CPU-бэкенд: нижняя граница для понимания вклада карты
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf`
- **Данные профиля:** весов на диске 2.4 ГБ, квант Q4_0, тип dense, контекст 32k
- **Движок:** llamacpp-cpu, карты: CPU-бэкенд
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cpu/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 0 -a bench``
- **Состояние:** измерен: decode **8.9** tok/s  префилл 61.4 tok/s  загрузка 14.04 с  пик VRAM 12 MiB

### `vllm-gemma4-31b-fp8-2gpu` — Gemma4-31B-it

- **Зачем:** vLLM tensor parallel на двух картах; 65k — потолок под FP8-веса на 2×24GB; util 0.95: KV 65k не влезал при 0.9
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/RedHatAI/gemma-4-31B-it-FP8-block`
- **Данные профиля:** весов на диске 31.0 ГБ, квант FP8, тип dense, контекст 64k
- **Движок:** vllm, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.95 --max-model-len=65536 --enforce-eager --tensor-parallel-size=2``
- **Состояние:** измерен: decode **8.4** tok/s  префилл 1 377.2 tok/s  загрузка 204.27 с  пик VRAM 70803 MiB

### `vllm-jev-27b-vl-3gpu` — JEV-27B-VL

- **Зачем:** Мультимодальная 27B в vLLM — проверка поддержки VL-архитектуры
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/autotrust/JEV-27B-VL`
- **Данные профиля:** весов на диске 51.7 ГБ, квант bf16, тип dense, контекст 256k
- **Движок:** vllm, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1), GPU3 (PCIe x1)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.92 --max-model-len=262144 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=4``
- **Состояние:** измерен: decode **8.7** tok/s  префилл 138.4 tok/s  загрузка 406.26 с  пик VRAM 87976 MiB

### `vllm-qwen3-4b` — Qwen3-4B

- **Зачем:** vLLM: safetensors вместо GGUF, другой планировщик
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3-4B`
- **Данные профиля:** весов на диске 7.5 ГБ, квант bf16, тип dense, контекст 40k
- **Движок:** vllm, карты: GPU1 (PCIe x16)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.85 --max-model-len=40960 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=1``
- **Состояние:** измерен: decode **27.1** tok/s  префилл 7 123.2 tok/s  загрузка 63.05 с  пик VRAM 20943 MiB

### `vllm-qwen3-vl-8b` — Qwen3-VL-8B-Instruct

- **Зачем:** vLLM на модели с мультимодальностью
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3-VL-8B-Instruct`
- **Данные профиля:** весов на диске 16.3 ГБ, квант bf16, тип dense, контекст 128k
- **Движок:** vllm, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.85 --max-model-len=131072 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=2``
- **Состояние:** измерен: decode **19.4** tok/s  префилл 4 235.6 tok/s  загрузка 135.1 с  пик VRAM 39218 MiB

### `vllm-qwen35-27b-3gpu` — Qwen3.5-27B

- **Зачем:** bf16-27B на трёх картах: единственный способ проверить, тянет ли стенд 27B без кванта
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3.5-27B`
- **Данные профиля:** весов на диске 51.7 ГБ, квант bf16, тип dense, контекст 256k
- **Движок:** vllm, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1), GPU3 (PCIe x1)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.92 --max-model-len=262144 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=4``
- **Состояние:** измерен: decode **8.5** tok/s  префилл 138.8 tok/s  загрузка 410.27 с  пик VRAM 87976 MiB

### `vllm-qwen38-27b-3gpu` — Qwen3.8-27B (bf16)

- **Зачем:** То же для Qwen3.8-27B: сравнение с его же GGUF-квантами по скорости
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3.8-27B`
- **Данные профиля:** весов на диске 51.7 ГБ, квант bf16, тип dense, контекст 256k
- **Движок:** vllm, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1), GPU3 (PCIe x1)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.92 --max-model-len=262144 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=4``
- **Состояние:** измерен: decode **8.6** tok/s  префилл 138.3 tok/s  загрузка 415.29 с  пик VRAM 87976 MiB

### `vllm-reliquary-qwen3-4b` — qwen3-4b-base-dapo-v4

- **Зачем:** vLLM там, где на стенде только safetensors: базовая модель дообучения, без файла GGUF
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/ReliquaryForge/qwen3-4b-base-dapo-v4`
- **Данные профиля:** весов на диске 7.5 ГБ, квант bf16, тип dense, контекст 32k
- **Движок:** vllm, карты: GPU1 (PCIe x16)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.85 --max-model-len=32768 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=1``
- **Состояние:** измерен: decode **27.2** tok/s  префилл 6 977.7 tok/s  загрузка 71.08 с  пик VRAM 20961 MiB

### `vllm-sky06-qwen25-coder-15b` — qwen2.5-coder-1.5b-agentic-sft

- **Зачем:** vLLM на самой мелкой модели лаунчера — нижняя граница задержки
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Sky-06/qwen2.5-coder-1.5b-agentic-sft`
- **Данные профиля:** весов на диске 2.9 ГБ, квант bf16, тип dense, контекст 32k
- **Движок:** vllm, карты: GPU1 (PCIe x16)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.85 --max-model-len=32768 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=1``
- **Состояние:** измерен: decode **39.7** tok/s  префилл 16 549.3 tok/s  загрузка 40.04 с  пик VRAM 20947 MiB

### `q38-jc-q4km-vulkan` — Qwen3.8-27B-Uncensored

- **Зачем:** llama.cpp Vulkan против CUDA на той же модели
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 15.7 ГБ, квант Q4_K_M, тип dense, контекст 256k
- **Движок:** llamacpp-vulkan, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/vulkan/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench --device Vulkan0,Vulkan1``
- **Состояние:** измерен: decode **35.9** tok/s  префилл 1 565.8 tok/s  загрузка 65.81 с  пик VRAM 57609 MiB

### `vllm-qwen35-27b-heretic-3gpu` — Qwen3.5-27B-heretic

- **Зачем:** Дообученный вариант 27B в vLLM: проверка, поднимается ли он вообще; TP=4 обязателен: TP=3 запрещён vision-башней (её num_heads=16 не делится на 3), а TP=2 не влезает по памяти (веса 51 ГБ > 24 ГБ на карту); 128k: 256k не влезает в 4×24 ГБ вместе с весами
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/coder3101/Qwen3.5-27B-heretic`
- **Данные профиля:** весов на диске 51.0 ГБ, квант bf16, тип dense, контекст 128k
- **Движок:** vllm, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1), GPU3 (PCIe x1)
- **Команда:** ``vllm serve --gpu-memory-utilization=0.92 --max-model-len=131072 --dtype=bfloat16 --enforce-eager --tensor-parallel-size=4``
- **Состояние:** измерен: decode **8.7** tok/s  префилл 138.5 tok/s  загрузка 449.58 с  пик VRAM 87512 MiB

### `q38-exl3-vllm-1gpu` — Qwen3.8-27B-pi-EXL3

- **Зачем:** EXL3-чекпоинт на новом движке exl3-vLLM (vLLM 0.31 + exllamav3 1.5.1) без конвертации в GGUF; 65k и TP=1 — предел: на TP=2 движок падает, 128k не влезает по KV
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JRamirez-UAB/Qwen3.8-27B-pi-EXL3-3.85bpw-24GB`
- **Данные профиля:** весов на диске 14.0 ГБ, квант EXL3 3.85bpw, тип dense, контекст 64k
- **Движок:** vllm-exl3, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **7.6** tok/s  префилл 1 068.5 tok/s  загрузка 69.76 с  пик VRAM 23313 MiB

### `q38-exl3-vllm-1gpu-cudagraph` — Qwen3.8-27B-pi-EXL3

- **Зачем:** тот же профиль, что q38-exl3-vllm-1gpu, но без --enforce-eager: с CUDA-графами, как работает прод exl3-pi-live; показывает, сколько decode съедает eager-режим на пути плагина EXL3; --max-num-seqs 4 (= параллельность замера): с умолчанием 256 профилирование CUDA-графов резервирует рекуррентное состояние linear-attention на 256 последовательностей (12.25 ГиБ) и падает в OOM
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JRamirez-UAB/Qwen3.8-27B-pi-EXL3-3.85bpw-24GB`
- **Данные профиля:** весов на диске 14.0 ГБ, квант EXL3 3.85bpw, тип dense, контекст 64k
- **Движок:** vllm-exl3, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **47.7** tok/s  префилл 1 198.2 tok/s  загрузка 261.6 с  пик VRAM 23129 MiB

### `q38-exl3-tabbyapi-1gpu` — Qwen3.8-27B-pi-EXL3

- **Зачем:** TabbyAPI (exllamav3 1.6.4); тот же EXL3-чекпоинт, что у q38-exl3-vllm-1gpu, но с embed_tokens, деквантованным из INT8 OrcaSAQ2 в bf16 (scripts/make_embed_bf16.py): нативный exllamav3 не читает INT8-эмбеддинг плагина; 65k и одна карта — пара к q38-exl3-vllm-1gpu для сравнения движков 1:1
- **Модель:** `/home/nek/projects/bench/models/Qwen3.8-27B-pi-EXL3-3.85bpw-embed-bf16`
- **Данные профиля:** весов на диске 14.0 ГБ, квант EXL3 3.85bpw, тип dense, контекст 64k
- **Движок:** tabbyapi, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **45.0** tok/s  префилл 999.9 tok/s  загрузка 55.7 с  пик VRAM 18139 MiB

### `q38-exl3-tabbyapi-2gpu` — Qwen3.8-27B-pi-EXL3

- **Зачем:** TabbyAPI, максимальный контекст 262k с FP16-кешем: 16 ГиБ KV + ~16.4 ГиБ весов на одну карту не влезают, поэтому TP=2; тот же EXL3-чекпоинт, что у q38-exl3-vllm-1gpu, но с embed_tokens, деквантованным из INT8 OrcaSAQ2 в bf16 (scripts/make_embed_bf16.py): нативный exllamav3 не читает INT8-эмбеддинг плагина
- **Модель:** `/home/nek/projects/bench/models/Qwen3.8-27B-pi-EXL3-3.85bpw-embed-bf16`
- **Данные профиля:** весов на диске 14.0 ГБ, квант EXL3 3.85bpw, тип dense, контекст 256k
- **Движок:** tabbyapi, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **57.8** tok/s  префилл 1 271.4 tok/s  загрузка 89.63 с  пик VRAM 31620 MiB

### `q38-exl3-tabbyapi-1gpu-q4kv` — Qwen3.8-27B-pi-EXL3

- **Зачем:** TabbyAPI, максимальный контекст 262k на одной 24 ГБ карте за счёт Q4-кеша (4 ГиБ KV вместо 16); тот же EXL3-чекпоинт, что у q38-exl3-vllm-1gpu, но с embed_tokens, деквантованным из INT8 OrcaSAQ2 в bf16 (scripts/make_embed_bf16.py): нативный exllamav3 не читает INT8-эмбеддинг плагина
- **Модель:** `/home/nek/projects/bench/models/Qwen3.8-27B-pi-EXL3-3.85bpw-embed-bf16`
- **Данные профиля:** весов на диске 14.0 ГБ, квант EXL3 3.85bpw, тип dense, контекст 256k
- **Движок:** tabbyapi, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **44.7** tok/s  префилл 987.0 tok/s  загрузка 37.52 с  пик VRAM 19511 MiB

### `qwen38-hyperqwen` — Qwen3.8-27B

- **Зачем:** HyperQwen (vLLM 0.31 + патчи club-3090): DFlash2 на 7 токенов, CTX=fast (bf16 KV, 64K), prefix cache, одна сессия; inference лаунчера, запуск через оркестратор; спекулятивное декодирование на синтетических промптах бенча даёт завышенный decode относительно реальных текстов
- **Модель:** `/data/eva-brain/llm-launcher/models/hyperqwen/Qwen3.8-27B-W4A16-AutoRound-fast`
- **Данные профиля:** весов на диске 15.8 ГБ, квант W4A16 AutoRound, тип dense, контекст 64k
- **Движок:** hyperqwen, карты: GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **239.5** tok/s  префилл 1 284.3 tok/s  загрузка 193.3 с  пик VRAM 23306 MiB

### `qwen38-vllm-ultrafast` — Qwen3.8-27B

- **Зачем:** vLLM 0.32 + club-3090: спекуляция DFlash2 (W4A16-драфт, 7 токенов), FLASH_ATTN, fp8 KV, max-num-seqs 1; inference лаунчера, запуск через оркестратор; спекулятивное декодирование на синтетических промптах бенча даёт завышенный decode относительно реальных текстов
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound`
- **Данные профиля:** весов на диске 19.0 ГБ, квант int4 AutoRound, тип dense, контекст 256k
- **Движок:** vllm-club3090, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **190.8** tok/s  префилл 2 348.5 tok/s  загрузка 252.0 с  пик VRAM 45336 MiB

### `qwen38-sgl-superfast` — Qwen3.8-27B

- **Зачем:** SGLang 0.5.22 + club-3090: спекуляция DFLASH (DFlash2-драфт), fp8 KV, max-running-requests 1; inference лаунчера, запуск через оркестратор; спекулятивное декодирование на синтетических промптах бенча даёт завышенный decode относительно реальных текстов
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound`
- **Данные профиля:** весов на диске 19.0 ГБ, квант int4 AutoRound, тип dense, контекст 256k
- **Движок:** sglang, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **164.0** tok/s  префилл 1 896.8 tok/s  загрузка 233.4 с  пик VRAM 44793 MiB

### `qwen38-vllm-fast` — Qwen3.8-27B

- **Зачем:** vLLM 0.32 + club-3090: спекуляция MTP (4 токена), fp8 KV, max-num-seqs 8; inference лаунчера, запуск через оркестратор; спекулятивное декодирование на синтетических промптах бенча даёт завышенный decode относительно реальных текстов
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound`
- **Данные профиля:** весов на диске 19.0 ГБ, квант int4 AutoRound, тип dense, контекст 256k
- **Движок:** vllm-club3090, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **132.2** tok/s  префилл 2 243.6 tok/s  загрузка 500.2 с  пик VRAM 44512 MiB

### `qwen38-vllm-ultramax` — Qwen3.8-27B

- **Зачем:** vLLM 0.32 + club-3090, FP8-веса: спекуляция DFlash2 (7 токенов), fp8 KV, max-num-seqs 1, vision; inference лаунчера, запуск через оркестратор; спекулятивное декодирование на синтетических промптах бенча даёт завышенный decode относительно реальных текстов
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Qwen/Qwen3.8-27B-FP8`
- **Данные профиля:** весов на диске 30.9 ГБ, квант FP8, тип dense, контекст 256k
- **Движок:** vllm-club3090, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **140.0** tok/s  префилл 1 562.5 tok/s  загрузка 236.9 с  пик VRAM 45504 MiB

### `qwen38-sgl-fast` — Qwen3.8-27B

- **Зачем:** SGLang 0.5.22 + club-3090: спекуляция EAGLE (4 шага, 5 токенов), fp8 KV, max-running-requests 2; inference лаунчера, запуск через оркестратор; спекулятивное декодирование на синтетических промптах бенча даёт завышенный decode относительно реальных текстов
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/Frozenlock/Qwen3.8-27B-int4-AutoRound`
- **Данные профиля:** весов на диске 19.0 ГБ, квант int4 AutoRound, тип dense, контекст 256k
- **Движок:** sglang, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 ``
- **Состояние:** измерен: decode **118.7** tok/s  префилл 1 924.4 tok/s  загрузка 208.6 с  пик VRAM 46157 MiB

## Квант

Сколько стоит качество: как квант меняет скорость генерации, префилл, память и загрузку

### `q38-hau-iq3xs-1gpu` — Qwen3.8-27B-Uncensored HauhauCS Aggressive

- **Зачем:** Другая сборка той же модели: проверка собственного набора квантов
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf`
- **Данные профиля:** весов на диске 11.3 ГБ, квант IQ3_XS, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **49.9** tok/s  префилл 2 089.3 tok/s  загрузка 50.67 с  пик VRAM 53743 MiB

### `q38-hau-q6kp-1gpu` — Qwen3.8-27B-Uncensored HauhauCS Aggressive

- **Зачем:** Верхний квант во второй сборке
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf`
- **Данные профиля:** весов на диске 24.1 ГБ, квант Q6_K_P, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1``
- **Состояние:** измерен: decode **27.1** tok/s  префилл 2 144.5 tok/s  загрузка 120.22 с  пик VRAM 44841 MiB

### `q38-jc-iq2m-1gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Нижняя граница кванта для 27B: минимум весов, максимум скорости
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ2_M.gguf`
- **Данные профиля:** весов на диске 9.9 ГБ, квант IQ2_M, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **53.1** tok/s  префилл 1 944.7 tok/s  загрузка 41.46 с  пик VRAM 51871 MiB

### `q38-jc-iq4xs-1gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Рабочая середина по размеру
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ4_XS.gguf`
- **Данные профиля:** весов на диске 14.3 ГБ, квант IQ4_XS, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **47.2** tok/s  префилл 2 265.1 tok/s  загрузка 81.11 с  пик VRAM 33740 MiB

### `q38-jc-q4km-1gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Опорная точка: самый ходовой квант, с ним сравниваются все остальные
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 15.7 ГБ, квант Q4_K_M, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **43.5** tok/s  префилл 2 116.3 tok/s  загрузка 78.12 с  пик VRAM 35100 MiB

### `q38-jc-q5km-1gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Шаг вверх по качеству от опорной точки
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q5_K_M.gguf`
- **Данные профиля:** весов на диске 18.2 ГБ, квант Q5_K_M, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **38.7** tok/s  префилл 2 066.7 tok/s  загрузка 77.11 с  пик VRAM 37508 MiB

### `q38-jc-q6k-1gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Ещё выше качество, близко к потолку одной карты
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q6_K.gguf`
- **Данные профиля:** весов на диске 20.9 ГБ, квант Q6_K, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1``
- **Состояние:** измерен: decode **32.6** tok/s  префилл 2 247.2 tok/s  загрузка 95.13 с  пик VRAM 41569 MiB

### `q38-jc-q8-2gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Почти без потерь; в одну карту не влезает, поэтому сплит
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q8_0.gguf`
- **Данные профиля:** весов на диске 27.1 ГБ, квант Q8_0, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1``
- **Состояние:** измерен: decode **26.9** tok/s  префилл 2 572.8 tok/s  загрузка 164.25 с  пик VRAM 47481 MiB

## Карта и шина

Влияние железа: одна линия PCIe против шестнадцати, сплит модели по 1/2/4 картам

### `q38-jc-q4km-2gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Сплит на две карты x16
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 15.7 ГБ, квант Q4_K_M, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **43.4** tok/s  префилл 2 118.3 tok/s  загрузка 70.11 с  пик VRAM 35100 MiB

### `q38-jc-q4km-4gpu` — Qwen3.8-27B-Uncensored

- **Зачем:** Сплит на все четыре карты, включая узкие
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 15.7 ГБ, квант Q4_K_M, тип dense, контекст 256k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16), GPU0 (PCIe x1), GPU3 (PCIe x1)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 262144 -ngl 999 -fa on -a bench -ts 1,1,1,1``
- **Состояние:** измерен: decode **38.9** tok/s  префилл 2 696.2 tok/s  загрузка 22.04 с  пик VRAM 38108 MiB

### `q38-jc-q4km-gpu0-x1` — Qwen3.8-27B-Uncensored

- **Зачем:** Та же модель и квант, но на карте с одной линией PCIe; 32k: 256k не влезает в одну карту, сравнение x1/x16 при равном 32k
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 15.7 ГБ, квант Q4_K_M, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU0 (PCIe x1)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **40.3** tok/s  префилл 1 141.7 tok/s  загрузка 89.0 с  пик VRAM 41076 MiB

## Историческая точка (32k)

Замеры до перехода на максимальный контекст: база, с которой сравнивается цена длинного контекста

### `q38-hau-iq3xs-1gpu-ctx32k` — Qwen3.8-27B-Uncensored HauhauCS Aggressive

- **Зачем:** Замер со старым контекстом 32768 — база для сравнения с максимальным контекстом
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf`
- **Данные профиля:** весов на диске 11.3 ГБ, квант IQ3_XS, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **46.7** tok/s  префилл 1 311.1 tok/s  загрузка 49.08 с  пик VRAM 14025 MiB

### `q38-jc-iq2m-1gpu-ctx32k` — Qwen3.8-27B-Uncensored

- **Зачем:** Замер со старым контекстом 32768 — база для сравнения с максимальным контекстом
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ2_M.gguf`
- **Данные профиля:** весов на диске 9.9 ГБ, квант IQ2_M, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **50.1** tok/s  префилл 1 185.5 tok/s  загрузка 41.07 с  пик VRAM 12153 MiB

### `q38-jc-iq4xs-1gpu-ctx32k` — Qwen3.8-27B-Uncensored

- **Зачем:** Замер со старым контекстом 32768 — база для сравнения с максимальным контекстом
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-IQ4_XS.gguf`
- **Данные профиля:** весов на диске 14.3 ГБ, квант IQ4_XS, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **46.6** tok/s  префилл 1 394.2 tok/s  загрузка 58.09 с  пик VRAM 16871 MiB

### `q38-jc-q4km-1gpu-ctx32k` — Qwen3.8-27B-Uncensored

- **Зачем:** Замер со старым контекстом 32768 — база для сравнения с максимальным контекстом
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf`
- **Данные профиля:** весов на диске 15.7 ГБ, квант Q4_K_M, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **42.8** tok/s  префилл 1 292.4 tok/s  загрузка 68.1 с  пик VRAM 18231 MiB

### `q38-jc-q5km-1gpu-ctx32k` — Qwen3.8-27B-Uncensored

- **Зачем:** Замер со старым контекстом 32768 — база для сравнения с максимальным контекстом
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q5_K_M.gguf`
- **Данные профиля:** весов на диске 18.2 ГБ, квант Q5_K_M, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **38.2** tok/s  префилл 1 260.4 tok/s  загрузка 74.12 с  пик VRAM 20639 MiB

### `q38-jc-q6k-1gpu-ctx32k` — Qwen3.8-27B-Uncensored

- **Зачем:** Замер со старым контекстом 32768 — база для сравнения с максимальным контекстом
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q6_K.gguf`
- **Данные профиля:** весов на диске 20.9 ГБ, квант Q6_K, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench``
- **Состояние:** измерен: decode **33.3** tok/s  префилл 1 175.3 tok/s  загрузка 84.12 с  пик VRAM 23197 MiB

### `q38-jc-q8-2gpu-ctx32k` — Qwen3.8-27B-Uncensored

- **Зачем:** Замер со старым контекстом 32768 — база для сравнения с максимальным контекстом
- **Модель:** `/data/eva-brain/llm-launcher/models/huggingface/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q8_0.gguf`
- **Данные профиля:** весов на диске 27.1 ГБ, квант Q8_0, тип dense, контекст 32k
- **Движок:** llamacpp, карты: GPU1 (PCIe x16), GPU2 (PCIe x16)
- **Команда:** ``/opt/eva/llm-engine/llama.cpp/cuda/llama-server -m <модель> --host 127.0.0.1 --port 25200 -c 32768 -ngl 999 -fa on -a bench -ts 1,1``
- **Состояние:** измерен: decode **28.0** tok/s  префилл 2 198.5 tok/s  загрузка 136.45 с  пик VRAM 29854 MiB

## Что одинаково у всех профилей

- Промпты ~512, 4096 и 16384 токенов, генерация 128 токенов, `temperature 0`; каждый промпт уникален по соли, иначе префиксный кеш завышает префилл.
- Перед замерами — прогрев; первый (холодный) запрос замеряется отдельно.
- Дополнительно 4 параллельных запроса — чтобы увидеть, как растёт суммарный throughput и падает скорость отдельного запроса.
- Между профилями юнит движка гасится: железо общее, параллельные прогоны исказили бы и скорость, и пики памяти.
- Пик VRAM снимается с `nvidia-smi`, пик RAM — из cgroup юнита модели.

