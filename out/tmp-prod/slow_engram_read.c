// LD_PRELOAD library of deepseek_helper_check.py's `ahead`: holds three row reads of the Engram
// table for SLOW_READ_SECONDS each, as a stalled disk would: the process's first read for each
// Engram layer, and the first read of the prefill chunk SLOW_READ_CHUNK (from 0), which the caller
// chooses so that it is read ahead. A chunk reads layer 1's rows, then layer 14's, so a read for
// layer 1 after one for layer 14 begins the next chunk. Every chunk must read some rows of both
// layers from the disk.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { PAGE_BYTES = 4096, ROWS_PER_PAGE = 28 };

// The table's rows end here; its list of frequent rows follows, which the server loads at startup.
static const off_t body_end = (off_t)(27429388 + 1) * PAGE_BYTES;
// Rows below this one belong to layer 1, the others to layer 14 (text/engram head offsets).
static const off_t second_layer_row = 384006168;

static int setting(const char* name) {
    const char* value = getenv(name);
    return value ? atoi(value) : 0;
}

static void hold_chosen_read(int layer) {
    static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    static int chunk, last_layer, first_held[2], chosen_held;
    pthread_mutex_lock(&mutex);
    if (layer < last_layer) { ++chunk; }
    last_layer     = layer;
    const int here = chunk;
    int hold       = 0;
    if (!first_held[layer]) {
        hold = first_held[layer] = 1;
    } else if (!chosen_held && here > 0 && here == setting("SLOW_READ_CHUNK")) {
        hold = chosen_held = 1;
    }
    pthread_mutex_unlock(&mutex);
    if (!hold) { return; }
    const int seconds    = setting("SLOW_READ_SECONDS");
    struct timespec left = {.tv_sec = seconds};
    while (nanosleep(&left, &left) != 0) {}
    fprintf(stderr, "held a row read of Engram module %d in chunk %d for %d s\n", layer, here,
            seconds);
}

ssize_t pread(int fd, void* buffer, size_t bytes, off_t offset) {
    static ssize_t (*_Atomic real)(int, void*, size_t, off_t);
    if (!real) { real = (ssize_t (*)(int, void*, size_t, off_t))dlsym(RTLD_NEXT, "pread"); }
    struct stat status;
    // No other file that the server opens is as large as the table.
    if (offset >= PAGE_BYTES && offset < body_end && fstat(fd, &status) == 0 &&
        status.st_size >= body_end) {
        hold_chosen_read(offset / PAGE_BYTES - 1 >= second_layer_row / ROWS_PER_PAGE);
    }
    return real(fd, buffer, bytes, offset);
}
