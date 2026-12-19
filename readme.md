# bench — универсальный бенчмарк локальных LLM

Инструмент для измерения скорости локальных языковых моделей на одном и том же
железе с разными движками, квантами и параметрами запуска. Прогоном можно
управлять вручную или через ИИ-агента (см. [AGENTS.md](AGENTS.md)).

Что измеряется:
- **TTFT** — время до первого токена;
- **префилл (prefill)** — скорость обработки промпта, tok/s;
- **генерация (decode)** — скорость выдачи токенов после первого, tok/s
  (по фактическому `usage.completion_tokens`, а не по числу SSE-чанков, поэтому
  корректно работает и со спекулятивным декодированием);
- **параллельная нагрузка** — медиана на запрос и суммарная пропускная способность;
- **память** — пик VRAM по картам профиля (`nvidia-smi`) и пик RAM процесса;
- **загрузка модели** — время от запуска до ответа `/health`.

Расширенный набор тестов (описан в [metodic.md](metodic.md), раздел 4):
реалистичные эссе и код на русском и английском (`essay-ru`, `essay-en`,
`code-ru`, `code-en`), длинный контекст (холодный префилл, граница окна,
needle-in-a-haystack), метрики спекулятивного декодирования (`tok/verify`,
acceptance rate), скан параллельности 1/2/4/8 и мульти-инстансы за роутером,
чередующиеся пары движков, микробенчмарки железа (GEMM/память), поиск
энергоэффективного оптимума по лимиту мощности (tokens/J), тесты качества
(function calling, vision, влияние кванта), контроль ухода на CPU и живучесть
сервера после сбоев.

Поддерживаемые режимы запуска:
- **llama.cpp** (CUDA / Vulkan / CPU), **vLLM** (включая сборки с EXL3),
  **TabbyAPI** — запускаются в изолированных транзиентных юнитах
  `systemd --user` и автоматически останавливаются после замера;
- **внешний сервер** (`base_url`) — замер уже запущенного OpenAI-совместимого
  endpoint'а без перезапуска.

## Требования

- Linux с `systemd --user` и Python 3.10+ (только стандартная библиотека для
  прогона и markdown-отчётов);
- NVIDIA GPU + `nvidia-smi` для замера VRAM;
- установленные движки (llama.cpp, vLLM и т. п.) и файлы моделей;
- для графиков и PDF — виртуальное окружение:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Быстрый старт

1. Отредактируйте [bench.config.json](bench.config.json):
   - `hardware` — опишите свои GPU (число карт, VRAM, приоритет `gpu_order`,
     медленные линии `slow_gpus`, топологию в `note`);
   - `engines` — укажите пути к бинарникам движков;
   - `tests` — замените примеры на свои профили.
2. Проверьте раскладку карт:

   ```bash
   python3 scripts/manifest.py
   ```

3. Запустите бенчмарк:

   ```bash
   python3 scripts/bench.py            # прогнать все неизмеренные профили
   python3 scripts/bench.py --only example-llamacpp-1gpu
   python3 scripts/bench.py --force example-llamacpp-1gpu
   python3 scripts/bench.py --status   # только пересобрать bench.md и task.md
   ```

Прогон идемпотентен: результат каждого профиля сохраняется в
`results/<label>.json`. После прерывания или перезагрузки достаточно повторить
ту же команду — измеренные профили будут пропущены, а изменённые параметры
профиля автоматически отправят его в очередь заново.

## Полный отчёт с графиками и PDF

```bash
python3 scripts/bench.py --status
python3 scripts/export_report_data.py
.venv/bin/python scripts/make_charts.py
python3 scripts/report_full.py
.venv/bin/python scripts/make_pdf.py
```

- `bench.md` — рейтинг, метрики по токенам, память и разбор по конфигурациям;
- `task.md` — план и карточки профилей с чеклистом выполнения;
- `report.md` + `reports/*.png` — полный отчёт со стендом, командами запуска,
  графиками и выводами;
- `report.pdf`, `bench.pdf`, `task.pdf` — PDF-версии отчётов.

## Формат профиля (`bench.config.json`)

| Поле | Назначение |
|---|---|
| `label` | Уникальное имя профиля (имя файла результата и имя модели в замере) |
| `engine` | `llamacpp`, `vllm`, `vllm-exl3`, `tabbyapi` или произвольное имя для `base_url` |
| `backend` | `cuda` (по умолчанию), `vulkan`, `cpu` — выбирает бинарник `llamacpp-<backend>` |
| `model` | Путь к `.gguf` или каталогу safetensors |
| `base_url` | URL уже запущенного OpenAI-совместимого сервера (вместо запуска через systemd) |
| `gpu_count` / `pin_gpus` | Число карт по `hardware.gpu_order` или явный список индексов |
| `family`, `family_name`, `quant`, `size_gb`, `kind`, `params_b` | Метаданные модели для группировки и отчётов |
| `group`, `stage`, `note` | Группа в отчётах, порядок этапа и цель профиля |
| `llama_args` / `vllm_args` / `tabby_args` | Аргументы командной строки движка |
| `uncensored`, `historical` | Нецензурированная модель (в конец очереди) / историческая точка (не перезамерять) |

Для llama.cpp указывайте аргументы списком пар, для vLLM и TabbyAPI — объектом:

```json
"llama_args": [["-c", 32768], ["-ngl", 99], ["-fa", "on"]],
"vllm_args": {"--max-model-len": 32768, "--enforce-eager": true}
```

## Структура репозитория

- `bench.config.json` — единственный источник истины о стенде и профилях;
- `scripts/bench.py` — раннер очереди, systemd-юнитов, логов и пересборки отчётов;
- `scripts/measure.py` — замер одного живого сервера по SSE;
- `scripts/manifest.py`, `scripts/bench_config.py` — манифест и раскладка карт;
- `scripts/report.py`, `scripts/task_report.py` — краткий отчёт и карточки профилей;
- `scripts/export_report_data.py`, `scripts/make_charts.py`, `scripts/report_full.py`,
  `scripts/make_pdf.py` — полный отчёт, графики и PDF;
- `scripts/fix_rw_mmap.c`, `scripts/build_fix_rw_mmap.sh` — LD_PRELOAD-шим для
  больших shard'ов safetensors при `vm.overcommit_memory=0`;
- `scripts/recompute_decode.py` — пересчёт decode из сохранённых результатов;
- `scripts/io_rss_sampler.py` — посекундная съёмка `/proc/<pid>/io` и RSS
  процесса инференса с фазами (load/warmup/bench);
- `scripts/sweep_2026-12-16/` — скрипты свип-теста «окно контекста × глубина»:
  прогон (`sweep_driver.py`), раскладка VRAM из логов (`vram_extract.py`),
  генератор отчёта (`generate_report.py`), пересборка графиков/страниц PDF
  (`rebuild_ram_chart.py`, `rebuild_report_full.py`, `reorder_tail.py`,
  `diskio_extract.py`);
- `testdata/` — корпус промптов свип-теста (дамп vLLM v1, вложенные префиксы
  2K–996K) + артефакты эталонного прогона для сверки воспроизведения
  (`reference/`); целостность — `SHA256SUMS`;
- `metodic.md` — методика, формулы метрик и правила сравнения;
- `model-context-sweep-test.md` — runbook свип-теста «окно контекста × глубина
  промпта», требования к отчёту и чек-лист проверки воспроизведения;
- `report-forms.md` — фиксированная форма отчётов (отчёт сетапа + сравнительный
  отчёт): обязательные разделы, правила ID прогонов, «Внешние зависимости»;
- `report-filling-guide.md` — методика заполнения форм: источники данных,
  provenance внешних артефактов (URL/версия/sha256/лицензия), проведение свипа
  на своём сервере, генерация графиков (`scripts/make_speed_compare.py`,
  пример конфига `scripts/compare.config.example.json`), PDF, чек-лист;
- `AGENTS.md` — инструкция для ИИ-агента.

Методика замера и формулы подробно описаны в [metodic.md](metodic.md).
