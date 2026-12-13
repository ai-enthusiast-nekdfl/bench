#!/usr/bin/env bash
# pp512 / tg128 по протоколу таблицы tinycoder (BENCHMARKS.md, «GPU Comparison»):
# tinycoder_bench и llama-bench чередуются, 3 пары подряд, на одной карте x16.
# Отличия от их стенда: RTX 3090 вместо 2080 Ti, 24 потока вместо 36, всё на GPU
# (их строка Ornith Q8_0 выгружает экспертов на CPU — здесь не мерили).
#
#   run_pp_tg.sh            все модели
#   run_pp_tg.sh bonsai     одну
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/raw/pp-tg
mkdir -p "$OUT"
TC=$HOME/.cache/tinycoder-bench/build/benchmarks/tinycoder_bench
PRISM="$(cd "$HERE/../.." && pwd)/tinycode/build/prism-llama.cpp/build/bin"
MAIN=/opt/eva/llm-engine/llama.cpp/cuda
MD=/data/eva-brain/llm-launcher/models/huggingface
BONSAI=$MD/prism-ml/Ternary-Bonsai-2-27B-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
ORN_Q4=$MD/ornith-ai/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-Q4_K_M.gguf
ORN_Q8=$MD/ornith-ai/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-Q8_0.gguf
EXL3=$MD/turboderp/Qwen3.8-27B-exl3-SC_1.60bpw_H3
TABBY_PY=/opt/eva/llm-engine/tabbyapi/venv/bin/python

unit() {  # unit <name> <gpus> <ld_path> <cmd...>
  local name=$1 gpus=$2 ld=$3; shift 3
  systemd-run --user --unit "bench-pptg-$name" --collect --wait --pipe \
    -E CUDA_VISIBLE_DEVICES="$gpus" -E LD_LIBRARY_PATH="$ld" -E TINYCODER_NO_CPU_FALLBACK=1 "$@"
}

tc() {  # tc <tag> <model>
  unit "tc-$1-$2" 1 "" "$TC" --model "$3" --n-prompts 512 --n-gen 128 --reps 3 --threads 24 --gpu \
    > "$OUT/tc-$1-$2.txt" 2>&1
  echo "  tinycoder rc=$? -> tc-$1-$2.txt"
}

llb() {  # llb <tag> <pair> <bin_dir> <gpus> <model>
  unit "llb-$1-$2" "$4" "$3" "$3/llama-bench" -m "$5" -ngl 99 -fa 1 -p 512 -n 128 -r 1 -t 24 -o json \
    > "$OUT/llb-$1-$2.json" 2> "$OUT/llb-$1-$2.err"
  echo "  llama-bench rc=$? -> llb-$1-$2.json"
}


exl3() {  # exl3 <pair> — exllamav3 по их скрипту exl3_baseline_bench.py (из исходников tinycoder)
  unit "exl3-$1" 1 "" "$TABBY_PY" -I "$HERE/exl3_baseline_bench.py" "$EXL3" > "$OUT/exl3-qwen38-$1.txt" 2>&1
  echo "  exllamav3 rc=$? -> exl3-qwen38-$1.txt"
}

for pair in 1 2 3; do
  if [ $# -eq 0 ] || [[ " $* " == *" bonsai "* ]]; then
    echo "== bonsai pair $pair"; tc bonsai $pair "$BONSAI"; llb bonsai $pair "$PRISM" 1 "$BONSAI"
  fi
  if [ $# -eq 0 ] || [[ " $* " == *" ornith-q4 "* ]]; then
    echo "== ornith-q4 pair $pair"; tc ornith-q4 $pair "$ORN_Q4"; llb ornith-q4 $pair "$MAIN" 1 "$ORN_Q4"
  fi
  if [ $# -eq 0 ] || [[ " $* " == *" ornith-q8 "* ]]; then
    # 34 ГиБ не влезают в одну карту: только llama.cpp на двух x16, tinycoder ушёл бы в CPU-гибрид
    echo "== ornith-q8 pair $pair"; llb ornith-q8 $pair "$MAIN" 1,2 "$ORN_Q8"
  fi
  if [ $# -eq 0 ] || [[ " $* " == *" qwen38-exl3 "* ]]; then
    echo "== qwen38-exl3 pair $pair"; tc qwen38-exl3 $pair "$EXL3"; exl3 $pair
  fi
done
