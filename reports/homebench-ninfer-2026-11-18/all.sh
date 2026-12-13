#!/bin/bash
set -u
D=$(dirname "$(readlink -f "$0")"); cd "$D"
M=/data/eva-brain/llm-launcher/models/huggingface
for name in warlaxz neroued; do
  case $name in warlaxz) mp=$M/WarlaxZ/Qwen3.8-27B-NInfer-3090/qwen3_8_27b.ninfer;; neroued) mp=$M/neroued/Qwen3.8-27B-NInfer/qwen3_8_27b.ninfer;; esac
  systemctl --user stop hb-ninfer 2>/dev/null; systemctl --user reset-failed hb-ninfer 2>/dev/null; sleep 3
  systemd-run --user --unit=hb-ninfer -E CUDA_VISIBLE_DEVICES=0 /opt/eva/llm-launcher/bin/ninfer-serve $mp --host 127.0.0.1 --port 25300 --model-id ninfer --no-thinking --greedy --max-concurrency 4 --max-context 16384 --fit-context 8192
  for i in $(seq 180); do [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:25300/health)" = 200 ] && break; sleep 5; done
  for mode in few zero; do
    echo "== $name $mode $(date +%T)"; t=$(date +%s)
    python3 -I run_hb.py repo res_${name}_${mode}.jsonl http://127.0.0.1:25300 60 $mode 4
    echo "$name $mode $(( $(date +%s)-t ))s" >> timing.txt
  done
done
systemctl --user stop hb-ninfer
python3 -I score.py res_*.jsonl > scores.txt
echo DONE
