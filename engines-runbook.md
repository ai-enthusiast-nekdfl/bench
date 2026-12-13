# Ранбук: сборка движков и запуск инференсов (NInfer-3090 v0.25.0, seppia v0.6.3)

Стенд: 4 × RTX 3090 24 ГиБ (sm_86), драйвер 595.112.07, Xeon E5-2673 v4, 121 ГиБ RAM,
PCIe Gen1 x16 (GPU3 — Gen2). Все пути — `/opt/eva/llm-launcher/lib/plugins/<плагин>/engines/<движок>/`
(лаунчер) и `/data/eva-brain/llm-launcher/models/huggingface/<repo>/` (модели).

---

## 1. Движки: откуда скачать, установка (патчи не требуются)

### NInfer-3090 v0.25.0-rtx3090

- **Источник**: `github.com/ashalliants/ninfer-3090` → Releases.
- **Архив**: `ninfer-rtx3090-linux-x64-0.25.0-rtx3090.tar.gz` (454 506 050 B),
  SHA256 `4e93c84ba66467ea6e40d0793499ff8a76ed7587aa8abfe64c956dd6b5db317f`.
- **Установка** (в каталог плагина `ninfer/engines/ninfer-3090/`; патчей нет — замена бинарников):
  1. бэкап старой версии (`tar` каталога движка);
  2. из архива: `libexec/ninfer-serve` (550 796 672 B), `libexec/ninfer_bench`;
     `libexec/ninfer` → симлинк на `ninfer-serve`;
  3. `lib/` **не трогать** — бандл ffmpeg 6.1.2 + CUDA cu12 от 0.16.0 (soname-совместим);
  4. обёртки `bin/` не менять: `LD_LIBRARY_PATH=$here/../lib exec $here/../libexec/ninfer-serve "$@"`;
  5. обновить `VERSION` и `release-*`, скопировать `profiles/` из архива.
- **Проверка**: `bin/ninfer-serve --version` → `0.25.0-rtx3090`;
  в лаунчере `POST /plugins/6/recheck` → `available: true`.

### seppia v0.6.3 (cu134)

- **Источник**: `github.com/sfumato-ai/seppia` → Releases; либо установщик
  `curl -fsSL https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.sh | sh`
  (переменная `SEPPIA_CUDA=cu134`).
- **Архив**: `seppia-linux-x86_64-cu134.tar.gz`,
  SHA256 `6472fb031479f854afeb7e085785d0e7fc7a082f2415b8f065851f40fa0cc3f7`.
- **Выбор варианта**: `cu134` — драйвер ≥580, CUDA 13 (L2-подсказки); на стенде 595 → `cu134`.
  Fatbin: sm_86/89/120. Самодостаточен (свои `libcudart.so.13`, `libcublasLt.so.13` в `lib/`).
- **Установка**: каталог `seppia/engines/seppia/` — `bin/seppia-cu134` (обёртка:
  `LD_LIBRARY_PATH=$here/../lib exec $here/../libexec/seppia-cu134`), `libexec/seppia-cu134`,
  `lib/`. Патчей нет.
- **Проверка**: `bin/seppia-cu134 --version` → `v0.6.3`; `bin/seppia-cu134 doctor <MODEL>`.

---

## 2. Модели: ссылки HuggingFace, файлы, локальные пути

| Модель | HF | Локальный каталог | Файлы (размер, SHA256) |
|---|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS (GGUF, seppia) | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | `unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/` | шард 1 `…-00001-of-00002.gguf` (20 516 282 464), шард 2 `…-00002-of-00002.gguf` (11 520 258 240; PLE/MTP-таблица) |
| Qwen4-35B-A3B UD-IQ4_XS (NInfer-контейнер) | https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090 | `WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/` | `qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer` (20 906 075 904, `a9fa65b6…`), `…mtp.ninfer.ngram` (11 703 123 968, `49ed1369…`), `…mtp.ninfer.expert-state` |
| Qwen3.8-27B (NInfer-контейнер) | https://huggingface.co/WarlaxZ/Qwen3.8-27B-NInfer-3090 | `WarlaxZ/Qwen3.8-27B-NInfer-3090/` | `qwen3_8_27b.ninfer` (18 979 828 480, `38304957…`; grouped_search, ревизия 2026-11-16) |
| DFlash2-драфтер для Qwen4 (seppia) | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | `RadixArk/Qwen4-35B-A3B-Dflash2/` | `model.safetensors` (790 326 352), `config.json` |

Скачивание (пример; `hf`/`huggingface-cli` на стенде нет — через curl):

```bash
D=/data/eva-brain/llm-launcher/models/huggingface
curl -sSL -o "$D/RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors" \
  https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors
# остальные — аналогично: huggingface.co/<repo>/resolve/main/<file>
# после скачивания: cd <каталог> && sha256sum -c SHA256SUMS (где есть)
```

---

## 3. Переменные окружения

Оркестратор лаунчера передаёт каждому движку один и тот же стандартный префикс
(сверено через `/launch-command/preview`):

```text
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
CUDA_VISIBLE_DEVICES=<0…3 — карта из gpu_ids профиля>
HOME=/opt/eva/llm-launcher/var/lib
XDG_CACHE_HOME=/opt/eva/llm-launcher/var/cache
XDG_CONFIG_HOME=/opt/eva/llm-launcher/var/lib/.config
XDG_DATA_HOME=/opt/eva/llm-launcher/var/lib/.local/share
XDG_STATE_HOME=/opt/eva/llm-launcher/var/lib/.local/state
TMPDIR=/opt/eva/llm-launcher/var/tmp
PIP_CACHE_DIR=/opt/eva/llm-launcher/var/cache/pip
HF_HOME=/opt/eva/llm-launcher/var/cache/huggingface
VLLM_CACHE_ROOT=/opt/eva/llm-launcher/var/cache/vllm
TRITON_CACHE_DIR=/opt/eva/llm-launcher/var/cache/triton
CUDA_CACHE_PATH=/opt/eva/llm-launcher/var/cache/nv/ComputeCache
TORCHINDUCTOR_CACHE_DIR=/opt/eva/llm-launcher/var/cache/torchinductor
FLASHINFER_WORKSPACE_BASE=/opt/eva/llm-launcher/var/cache/flashinfer
NUMBA_CACHE_DIR=/opt/eva/llm-launcher/var/cache/numba
MPLCONFIGDIR=/opt/eva/llm-launcher/var/cache/matplotlib
```

Дополнительно:
- `LD_LIBRARY_PATH=<engine>/lib` — проставляет обёртка `bin/`; при запуске
  `libexec/` напрямую экспортировать вручную.
- `SEPPIA_CUDA` (`cu134`/`cu128`) — только установщик seppia; `SEPPIA_KV_DISK_DIR`
  (NVMe-паркинг KV) и `SEPPIA_API_KEY` (auth на `/v1/*`) — опциональны.
- Юниты лаунчера наследуют `RLIMIT_MEMLOCK=8 МиБ`; NInfer пинит 9.8–15.9 ГиБ —
  нужен флаг `--allow-unlocked-host-memory` (драйвер 595 пинит фактически).
  seppia не требует. При прямом запуске из shell лимитов нет, но флаг безвреден —
  оставлен для воспроизводимости.

Ниже команды даны **в полном юнит-формате** (префикс + argv одной строкой), как их
исполняет лаунчер; `CUDA_VISIBLE_DEVICES` указан для конкретной карты прогона.

---

## 4. Команды запуска (полные) и характеристика каждой

### 4.1 NInfer + Qwen4-35B-A3B UD-IQ4_XS, окно 512k (MTP2)

**Инференс**: MoE 35B-A3B в NInfer-контейнере; MTP-спекуляция (2 драфта); KV int8 ~6 ГиБ;
эксперты 77% в VRAM / остаток в pinned RAM; decode 172–258 tok/s (короткие/средние),
209 tok/s @ 471k; префилл ~2.1–2.3k tok/s; VRAM-пик ~23.7 ГиБ; ~347 Вт; старт ~25–60 с.

```bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_VISIBLE_DEVICES=1 HOME=/opt/eva/llm-launcher/var/lib XDG_CACHE_HOME=/opt/eva/llm-launcher/var/cache XDG_CONFIG_HOME=/opt/eva/llm-launcher/var/lib/.config XDG_DATA_HOME=/opt/eva/llm-launcher/var/lib/.local/share XDG_STATE_HOME=/opt/eva/llm-launcher/var/lib/.local/state TMPDIR=/opt/eva/llm-launcher/var/tmp PIP_CACHE_DIR=/opt/eva/llm-launcher/var/cache/pip HF_HOME=/opt/eva/llm-launcher/var/cache/huggingface VLLM_CACHE_ROOT=/opt/eva/llm-launcher/var/cache/vllm TRITON_CACHE_DIR=/opt/eva/llm-launcher/var/cache/triton CUDA_CACHE_PATH=/opt/eva/llm-launcher/var/cache/nv/ComputeCache TORCHINDUCTOR_CACHE_DIR=/opt/eva/llm-launcher/var/cache/torchinductor FLASHINFER_WORKSPACE_BASE=/opt/eva/llm-launcher/var/cache/flashinfer NUMBA_CACHE_DIR=/opt/eva/llm-launcher/var/cache/numba MPLCONFIGDIR=/opt/eva/llm-launcher/var/cache/matplotlib /opt/eva/llm-launcher/lib/plugins/ninfer/engines/ninfer-3090/bin/ninfer-serve /data/eva-brain/llm-launcher/models/huggingface/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer --host 0.0.0.0 --port 20042 --model-id ninfer-qwen4-512k --ngram-volume /data/eva-brain/llm-launcher/models/huggingface/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer.ngram --partial-ram-residency --max-concurrency 1 --max-context 524288 --kv-capacity 524288 --kv-dtype int8 --prefill-chunk 1024 --spec mtp --draft-tokens 2 --mtp-joint-acceptance --gdn-async-commit --shared-expert-stream --gdn-head-map --prefill-cpu-share 0.4 --allow-unlocked-host-memory
```

Опции: `--ngram-volume` — n-gram-таблица для драфта MTP; `--partial-ram-residency` —
непоместившиеся эксперты в pinned RAM; `--max-concurrency 1` — запросы последовательно;
`--max-context/--kv-capacity 524288` — окно и ёмкость KV на 512k токенов; `--kv-dtype int8` —
KV int8; `--prefill-chunk 1024` — чанк префилла; `--spec mtp --draft-tokens 2
--mtp-joint-acceptance` — MTP-спекуляция, 2 драфта; `--gdn-async-commit`,
`--shared-expert-stream`, `--gdn-head-map` — оптимизации GDN/потока экспертов;
`--prefill-cpu-share 0.4` — доля CPU на префилл; `--allow-unlocked-host-memory` — обход
preflight-отказа по MEMLOCK.

### 4.2 NInfer + Qwen4-35B-A3B UD-IQ4_XS, окно 1M (MTP2)

**Инференс**: то же, окно 1 048 576; KV int8 12.03 ГиБ; кэш экспертов ужат до 40%
(4092 кадра), свободно 499 МиБ. На глубине — коллапс: decode 44.5 tok/s @ 947k,
префилл 1074 tok/s (TTFT 881.8 с). Окно держит, но на глубине практически непригоден;
рабочее окно этого движка для модели — 512k.

```bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_VISIBLE_DEVICES=2 HOME=/opt/eva/llm-launcher/var/lib XDG_CACHE_HOME=/opt/eva/llm-launcher/var/cache XDG_CONFIG_HOME=/opt/eva/llm-launcher/var/lib/.config XDG_DATA_HOME=/opt/eva/llm-launcher/var/lib/.local/share XDG_STATE_HOME=/opt/eva/llm-launcher/var/lib/.local/state TMPDIR=/opt/eva/llm-launcher/var/tmp PIP_CACHE_DIR=/opt/eva/llm-launcher/var/cache/pip HF_HOME=/opt/eva/llm-launcher/var/cache/huggingface VLLM_CACHE_ROOT=/opt/eva/llm-launcher/var/cache/vllm TRITON_CACHE_DIR=/opt/eva/llm-launcher/var/cache/triton CUDA_CACHE_PATH=/opt/eva/llm-launcher/var/cache/nv/ComputeCache TORCHINDUCTOR_CACHE_DIR=/opt/eva/llm-launcher/var/cache/torchinductor FLASHINFER_WORKSPACE_BASE=/opt/eva/llm-launcher/var/cache/flashinfer NUMBA_CACHE_DIR=/opt/eva/llm-launcher/var/cache/numba MPLCONFIGDIR=/opt/eva/llm-launcher/var/cache/matplotlib /opt/eva/llm-launcher/lib/plugins/ninfer/engines/ninfer-3090/bin/ninfer-serve /data/eva-brain/llm-launcher/models/huggingface/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer --host 0.0.0.0 --port 20046 --model-id ninfer-qwen4-1m --ngram-volume /data/eva-brain/llm-launcher/models/huggingface/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer.ngram --partial-ram-residency --max-concurrency 1 --max-context 1048576 --kv-capacity 1048576 --kv-dtype int8 --prefill-chunk 1024 --spec mtp --draft-tokens 2 --mtp-joint-acceptance --gdn-async-commit --shared-expert-stream --gdn-head-map --prefill-cpu-share 0.4 --allow-unlocked-host-memory
```

Отличие от 4.1: `--max-context 1048576 --kv-capacity 1048576` (иной port/model-id).

### 4.3 NInfer + Qwen3.8-27B, окно 200k (DFlash2)

**Инференс**: плотный 27B, контейнер grouped_search; DFlash2 K=7 + draft-head; KV rk4v4;
decode эссе/код 72.6/118.0 tok/s, 122.6 @ 182k; префилл ~3.0k (4k/16k), 1467 @ 182k;
VRAM-пик ~22.5 ГиБ; 350 Вт; старт ~60 с.

```bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_VISIBLE_DEVICES=0 HOME=/opt/eva/llm-launcher/var/lib XDG_CACHE_HOME=/opt/eva/llm-launcher/var/cache XDG_CONFIG_HOME=/opt/eva/llm-launcher/var/lib/.config XDG_DATA_HOME=/opt/eva/llm-launcher/var/lib/.local/share XDG_STATE_HOME=/opt/eva/llm-launcher/var/lib/.local/state TMPDIR=/opt/eva/llm-launcher/var/tmp PIP_CACHE_DIR=/opt/eva/llm-launcher/var/cache/pip HF_HOME=/opt/eva/llm-launcher/var/cache/huggingface VLLM_CACHE_ROOT=/opt/eva/llm-launcher/var/cache/vllm TRITON_CACHE_DIR=/opt/eva/llm-launcher/var/cache/triton CUDA_CACHE_PATH=/opt/eva/llm-launcher/var/cache/nv/ComputeCache TORCHINDUCTOR_CACHE_DIR=/opt/eva/llm-launcher/var/cache/torchinductor FLASHINFER_WORKSPACE_BASE=/opt/eva/llm-launcher/var/cache/flashinfer NUMBA_CACHE_DIR=/opt/eva/llm-launcher/var/cache/numba MPLCONFIGDIR=/opt/eva/llm-launcher/var/cache/matplotlib /opt/eva/llm-launcher/lib/plugins/ninfer/engines/ninfer-3090/bin/ninfer-serve /data/eva-brain/llm-launcher/models/huggingface/WarlaxZ/Qwen3.8-27B-NInfer-3090/qwen3_8_27b.ninfer --host 0.0.0.0 --port 20043 --model-id qwen38-ninfer-200k-v25 --max-concurrency 1 --prefill-chunk 4096 --max-context 204800 --kv-capacity 204800 --fit-context 32768 --kv-dtype rk4v4 --gdn-state-fp16 --prefill-cublas --vision --vision-residency overlay --max-pending-requests 16 --pending-timeout-ms 600000 --host-context-mib 2560 --spec dflash2 --draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15 --embedding-q4
```

Опции: `--spec dflash2 --draft-tokens 7 --lm-head-draft` — DFlash2 K=7 (для него
`--lm-head-draft` обязателен: top-k полного 6-битного head не поддерживается);
`--kv-dtype rk4v4` — KV-формат; `--max-context/--kv-capacity 204800` — окно 200k;
`--fit-context 32768` — минимум, под который движок ужмёт контекст при нехватке VRAM;
`--gdn-state-fp16`, `--prefill-cublas` — состояние GDN fp16, cublas-префилл (v0.25.0 для
этого артефакта принимает); `--vision --vision-residency overlay` — vision-башня в VRAM;
`--host-context-mib 2560` — хост-пул контекста; `--ngram-draft-tokens 15` — n-gram-драфт;
`--embedding-q4` — для этого артефакта no-op (эмбеддинг уже 4-битный).

### 4.4 seppia + Qwen4-35B-A3B UD-IQ4_XS (GGUF), окно 512k (DFlash2 + SealKV) — рекомендуемая

**Инференс**: MoE 35B-A3B из GGUF (PLE/MTP-таблица 11.5 ГиБ — mmap из host RAM, 0 VRAM);
DFlash2-драфтер (RadixArk) + SealKV 2.41 бит/значение (~1.7 ГиБ на 512k); decode
387 (503) / 238 (64k) / 181 (471k) tok/s; префилл 5.6–8.6k tok/s; needle 511k — найден;
VRAM ~23 ГиБ; ~350 Вт; старт 15–60 с. Дефект: intermittent-крах `rows.cu` на глубоком
промпте — повтор в новом процессе проходит.

```bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_VISIBLE_DEVICES=1 HOME=/opt/eva/llm-launcher/var/lib XDG_CACHE_HOME=/opt/eva/llm-launcher/var/cache XDG_CONFIG_HOME=/opt/eva/llm-launcher/var/lib/.config XDG_DATA_HOME=/opt/eva/llm-launcher/var/lib/.local/share XDG_STATE_HOME=/opt/eva/llm-launcher/var/lib/.local/state TMPDIR=/opt/eva/llm-launcher/var/tmp PIP_CACHE_DIR=/opt/eva/llm-launcher/var/cache/pip HF_HOME=/opt/eva/llm-launcher/var/cache/huggingface VLLM_CACHE_ROOT=/opt/eva/llm-launcher/var/cache/vllm TRITON_CACHE_DIR=/opt/eva/llm-launcher/var/cache/triton CUDA_CACHE_PATH=/opt/eva/llm-launcher/var/cache/nv/ComputeCache TORCHINDUCTOR_CACHE_DIR=/opt/eva/llm-launcher/var/cache/torchinductor FLASHINFER_WORKSPACE_BASE=/opt/eva/llm-launcher/var/cache/flashinfer NUMBA_CACHE_DIR=/opt/eva/llm-launcher/var/cache/numba MPLCONFIGDIR=/opt/eva/llm-launcher/var/cache/matplotlib /opt/eva/llm-launcher/lib/plugins/seppia/engines/seppia/bin/seppia-cu134 serve /data/eva-brain/llm-launcher/models/huggingface/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --host 0.0.0.0 --port 20044 --model-id seppia-qwen4-512k-df2 --drafter dflash2 --drafter-path /data/eva-brain/llm-launcher/models/huggingface/RadixArk/Qwen4-35B-A3B-Dflash2 --quant kv=seal2 --ctx 524288
```

Опции: MODEL — шард 1 (шард 2 с PLE/MTP-таблицей движок находит в том же каталоге);
`--drafter dflash2 --drafter-path <RadixArk>` — блочный диффузионный драфтер (block_size 8);
`--quant kv=seal2` — KV SealKV (ёмкость 512k–1M на 24 ГиБ); `--ctx 524288` — окно.
Дефолты, которые остаются: `--embed-host` (BF16-эмбеддинг в pinned RAM), `--kv-grow`
(VMM-расширение KV), CUDA-графы, профиль 3090 (auto). Опционально: `--api-key`,
`--vram-budget`, `--moe-host-mb`, `--prefill-chunk`, `--draft-tokens`, `--min-confidence`.

### 4.5 seppia + Qwen4-35B-A3B UD-IQ4_XS (GGUF), окно 1M (DFlash2 + SealKV)

**Инференс**: контекст 1 048 576 принят целиком; decode 165.9 tok/s @ 947k
(префилл 4127, TTFT 229.6 с); needle 1 008 871 — найден (239.7 tok/s, TTFT 255.1 с);
VRAM-пик 23 482 МиБ; 349.5 Вт.

```bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_VISIBLE_DEVICES=1 HOME=/opt/eva/llm-launcher/var/lib XDG_CACHE_HOME=/opt/eva/llm-launcher/var/cache XDG_CONFIG_HOME=/opt/eva/llm-launcher/var/lib/.config XDG_DATA_HOME=/opt/eva/llm-launcher/var/lib/.local/share XDG_STATE_HOME=/opt/eva/llm-launcher/var/lib/.local/state TMPDIR=/opt/eva/llm-launcher/var/tmp PIP_CACHE_DIR=/opt/eva/llm-launcher/var/cache/pip HF_HOME=/opt/eva/llm-launcher/var/cache/huggingface VLLM_CACHE_ROOT=/opt/eva/llm-launcher/var/cache/vllm TRITON_CACHE_DIR=/opt/eva/llm-launcher/var/cache/triton CUDA_CACHE_PATH=/opt/eva/llm-launcher/var/cache/nv/ComputeCache TORCHINDUCTOR_CACHE_DIR=/opt/eva/llm-launcher/var/cache/torchinductor FLASHINFER_WORKSPACE_BASE=/opt/eva/llm-launcher/var/cache/flashinfer NUMBA_CACHE_DIR=/opt/eva/llm-launcher/var/cache/numba MPLCONFIGDIR=/opt/eva/llm-launcher/var/cache/matplotlib /opt/eva/llm-launcher/lib/plugins/seppia/engines/seppia/bin/seppia-cu134 serve /data/eva-brain/llm-launcher/models/huggingface/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --host 0.0.0.0 --port 20045 --model-id seppia-qwen4-1m-df2 --drafter dflash2 --drafter-path /data/eva-brain/llm-launcher/models/huggingface/RadixArk/Qwen4-35B-A3B-Dflash2 --quant kv=seal2 --ctx 1048576
```

Отличие от 4.4: `--ctx 1048576` (иной port/model-id).

### 4.6 seppia bench — скрининг опций (в процессе, без лаунчера)

**Инференс**: встроенный бенчмарк (llm-serving-bench v3.3); использовался для сравнения
конфигураций drafter/KV (short suite, 48 промптов): DFlash2+seal2 @512k — 344.7 tok/s,
DFlash2+int8 @262k — 333.3.

```bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_VISIBLE_DEVICES=1 HOME=/opt/eva/llm-launcher/var/lib XDG_CACHE_HOME=/opt/eva/llm-launcher/var/cache XDG_CONFIG_HOME=/opt/eva/llm-launcher/var/lib/.config XDG_DATA_HOME=/opt/eva/llm-launcher/var/lib/.local/share XDG_STATE_HOME=/opt/eva/llm-launcher/var/lib/.local/state TMPDIR=/opt/eva/llm-launcher/var/tmp PIP_CACHE_DIR=/opt/eva/llm-launcher/var/cache/pip HF_HOME=/opt/eva/llm-launcher/var/cache/huggingface VLLM_CACHE_ROOT=/opt/eva/llm-launcher/var/cache/vllm TRITON_CACHE_DIR=/opt/eva/llm-launcher/var/cache/triton CUDA_CACHE_PATH=/opt/eva/llm-launcher/var/cache/nv/ComputeCache TORCHINDUCTOR_CACHE_DIR=/opt/eva/llm-launcher/var/cache/torchinductor FLASHINFER_WORKSPACE_BASE=/opt/eva/llm-launcher/var/cache/flashinfer NUMBA_CACHE_DIR=/opt/eva/llm-launcher/var/cache/numba MPLCONFIGDIR=/opt/eva/llm-launcher/var/cache/matplotlib /opt/eva/llm-launcher/lib/plugins/seppia/engines/seppia/bin/seppia-cu134 bench /data/eva-brain/llm-launcher/models/huggingface/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --drafter dflash2 --drafter-path /data/eva-brain/llm-launcher/models/huggingface/RadixArk/Qwen4-35B-A3B-Dflash2 --quant kv=seal2 --ctx 524288 --suite short --limit 8 --runs 1 --tokens 256 --json /tmp/bench-out.json
```

Опции: `--suite short|code|long|all` — набор; `--limit N` — промптов на категорию;
`--runs N` — повторов; `--tokens N` — генерация; `--lengths` — длины для `long`;
`--json` — машинный отчёт.

---

## 5. Запуск через лаунчер (продакшн-путь)

Те же команды ставит оркестратор: профиль (`POST /profiles`: `model_id`, `plugin_id`,
`gpu_ids`, `cli_options`) + inference (`POST /inferences`) → транзиентный юнит
`llm-<uuid>.service` с `CUDA_VISIBLE_DEVICES` из `gpu_ids` и `cli_options` как argv.
Сокет: `/opt/eva/llm-launcher/var/run/llm-launcher.sock`. Плагины: `NInfer-3090` (id 6),
`seppia cu134` (id 34). Модель регистрируется один раз (`POST /models`: `provider_id`,
`ref`, `file_path`). Health: `GET /health` движка (200 — готов); логи:
`GET /inferences/{id}/logs`.

Примечания:
- `--host 0.0.0.0` без `--api-key` — порт открыт в сеть стенда (предупреждение движка).
- NInfer: при `RLIMIT_MEMLOCK < пина` нужен `--allow-unlocked-host-memory` (см. §3).
- seppia: крах `rows.cu` на глубоких промптах (512k+) — intermittent, повтор в новом
  процессе проходит; кандидат в issue апстрима.
