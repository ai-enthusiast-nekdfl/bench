#!/usr/bin/env bash
# Сборка LD_PRELOAD-шима для загрузки больших shard'ов safetensors (см. fix_rw_mmap.c).
set -euo pipefail
cd "$(dirname "$0")"
gcc -shared -fPIC -O2 -o fix_rw_mmap.so fix_rw_mmap.c -ldl
echo "собрано: $(pwd)/fix_rw_mmap.so"
