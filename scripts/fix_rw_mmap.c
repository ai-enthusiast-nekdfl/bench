/* Закрывает баг загрузки больших shard'ов safetensors на этом стенде.
 *
 * Проблема (scripts/bench.py, профили vllm-gemma4-31b-* и vllm-qwen35-27b-heretic-3gpu):
 * safetensors 0.8.0 маппит файл весов приватным **записываемым** mmap
 * (PROT_READ|PROT_WRITE, MAP_PRIVATE). Ядро при vm.overcommit_memory=0 (heuristic)
 * отказывает в таком маппинге, если размер файла превышает свободную память+кеш:
 *   RuntimeError: unable to mmap 49784788364 bytes ... Cannot allocate memory (12)
 * Файлы-шарды меньше ~20 ГБ проходят, поэтому остальные vLLM-профили работали.
 * root для vm.overcommit_memory=1 недоступен, поэтому лишний PROT_WRITE снимается
 * на лету: файл открыт O_RDONLY, запись в такой файл всё равно невозможна.
 *
 * Собирается один раз: scripts/build_fix_rw_mmap.sh
 * Подключается через LD_LIBRARY_PATH-независимый LD_PRELOAD в bench.py
 * (только для движка vllm).
 *
 * gcc -shared -fPIC -O2 -o fix_rw_mmap.so fix_rw_mmap.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MMAP_CALL
#define MMAP_CALL mmap
#endif

typedef void *(*mmap_fn)(void *, size_t, int, int, int, off_t);

static void *call_mmap(mmap_fn real, void *addr, size_t length, int prot, int flags, int fd, off_t off) {
    if ((prot & PROT_WRITE) && (flags & MAP_PRIVATE) && fd >= 0) {
        int fd_flags = fcntl(fd, F_GETFL);
        if (fd_flags >= 0 && (fd_flags & O_ACCMODE) == O_RDONLY) {
            prot &= ~PROT_WRITE;
        }
    }
    return real(addr, length, prot, flags, fd, off);
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t off) {
    static mmap_fn real = 0;
    if (!real) real = (mmap_fn)dlsym(RTLD_NEXT, "mmap");
    return call_mmap(real, addr, length, prot, flags, fd, off);
}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off_t off) {
    static mmap_fn real = 0;
    if (!real) real = (mmap_fn)dlsym(RTLD_NEXT, "mmap64");
    return call_mmap(real, addr, length, prot, flags, fd, off);
}
