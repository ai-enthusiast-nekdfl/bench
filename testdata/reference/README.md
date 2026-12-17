# reference — артефакты эталонного прогона (2026-12-16)

Данные эталонного прогона свип-теста «окно контекста × глубина промпта»
(`ninfer-qwen4-window-depth-sweep-2026-12-16`). Назначение — **сверка
воспроизведения**: новый прогон должен давать ту же схему файлов и результаты
в пределах допусков runbook'а ([`../../model-context-sweep-test.md`](../../model-context-sweep-test.md),
раздел 8 — эталонные цифры, раздел «Проверка воспроизведения» — чек-лист).

## Состав

| Файл | Что содержит |
|---|---|
| `results.jsonl` | 14 прогонов bench (окна 200K–1M × глубины); схема — runbook §4.1 |
| `results_verify.jsonl` | 5 верификационных перезапусков p2k (по одному на окно) |
| `driver.log` | ход прогона: старт/остановка движков, ready, строки замеров (формат — runbook §4.2) |
| `diskio.json` | дисковый I/O по окнам (из журнал-строк движка; схема — `scripts/sweep_2026-12-16/diskio_extract.py`) |
| `w*.engine.log`, `w*.verify.engine.log` | логи движка по окнам: capacity/VRAM-строки (парсер — `scripts/sweep_2026-12-16/vram_extract.py`), n-gram block reads, предупреждения |
| `report.md` | эталонный отчёт (структура — шаблон для `generate_report.py`) |
| `report.pdf` | не прикладывается (*.pdf в .gitignore); собирался по правилам runbook §5 |
| `charts/` | 6 графиков эталона: decode, prefill, ttft, layout (VRAM), ram, disk |

## Окружение эталонного прогона

- ОС: Ubuntu 26.04.1 LTS, ядро 7.0.0-48-generic; Python 3.14.4.
- GPU: 4× RTX 3090 24 ГиБ (тест на GPU2), host RAM 121.5 ГиБ, PCIe ~11 ГиБ/с.
- Драйвер NVIDIA 595.112.07, CUDA 13.2.
- Движок: `ninfer-serve 0.26.0-rtx3090` (eva-optimized-ninfer-3090, llm-launcher
  plugin 37); бинарник
  `/data/eva-brain/llm-launcher/eva-optimized/engines/eva-optimized-ninfer-3090/bin/ninfer-serve`,
  исходники сборки `.../eva-optimized/build/ninfer-3090` (src+build, без git).
- Модель: `WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090` (IQ4_XS, MTP draft 3,
  веса 20.9 ГиБ), артефакт
  `/data/eva-brain/llm-launcher/models/huggingface/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090`.
- Флаги запуска и окна — runbook §2 (таблица) и §4 (драйвер).

## Патчи / аналоги

- Движок эталона — **кастомная сборка** (ninfer-3090 с eva-оптимизациями);
  в самом отчёте того прогона состояние патчей и версии ОС/драйвера детально
  не зафиксированы — по действующему правилу (runbook §5) **каждый отчёт
  обязан отражать**: фактические модель и движок (+версии), применённые патчи
  или аналог (если использован другой движок/модель), окружение (ОС, ядро,
  драйвер NVIDIA, CUDA, Python). Драйвер `sweep_driver.py` автособирает
  окружение в `environment.json` каталога прогона.
- Примечание: в engine- логах есть безобидные строки WARN про отсутствие
  `--api-key` (упоминание имени флага, секретов нет).

## Как использовать при воспроизведении

1. Прогнать тест по runbook'у (драйвер `scripts/sweep_2026-12-16/sweep_driver.py`)
   в свой каталог `reports/<test-name>-<date>/`.
2. Сверить `prompt_tokens` каждого прогона с эталонными (1950 / 199304 /
   399937 / 599869 / 799825 / 996436 — при том же корпусе `../p*.txt`).
3. Сравить свои `results.jsonl` / `driver.log` / `diskio.json` с этими же
   файлами здесь (схема полей — runbook §4.1–4.2).
4. Отчёт собрать `scripts/sweep_2026-12-16/generate_report.py` по правилам
   runbook §5 (включая блок «Окружение и патчи»).
