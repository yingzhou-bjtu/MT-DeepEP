#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
// One uniquely owned mmap for each process group, initialized before sharing.
// No allocator, logging, shared path lookup, or fallback collective on a failure.
typedef struct {
    pthread_mutex_t mu;
    uint64_t nonce, gen;
    unsigned members, width, arrived, fields;
    _Atomic int fatal;
    _Atomic uint32_t sequence;
    // [next_generation per rank][owner pid per rank][pending per rank][two result banks]
    int64_t tail[];
} group;
_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && sizeof(uint32_t) == sizeof(int), "shared 32-bit futex required");
size_t vote_size(unsigned members, unsigned width) {
    size_t a, b, total;
    if (!members || !width || __builtin_mul_overflow((size_t)members, 3 * sizeof(int64_t), &a) ||
        __builtin_mul_overflow((size_t)width, 2 * sizeof(int64_t), &b) || __builtin_add_overflow(a, b, &total) ||
        __builtin_add_overflow(total, sizeof(group), &total))
        return 0;
    return total;
}
int vote_init(group* g, size_t bytes, uint64_t nonce, unsigned members, unsigned width) {
    if (!nonce || !vote_size(members, width) || bytes != vote_size(members, width))
        return EINVAL;
    memset(g, 0, bytes);
    pthread_mutexattr_t a;
    int e = pthread_mutexattr_init(&a);
    if (e)
        return e;
    if (!(e = pthread_mutexattr_setpshared(&a, PTHREAD_PROCESS_SHARED)) && !(e = pthread_mutexattr_setrobust(&a, PTHREAD_MUTEX_ROBUST)))
        e = pthread_mutex_init(&g->mu, &a);
    pthread_mutexattr_destroy(&a);
    if (e)
        return e;
    g->members = members;
    g->width = width;
    g->nonce = nonce;
    atomic_init(&g->fatal, 0);
    atomic_init(&g->sequence, 0);
    return 0;
}
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000UL + ts.tv_nsec;
}
static struct timespec ts(uint64_t ns) {
    return (struct timespec){ns / 1000000000UL, ns % 1000000000UL};
}
static void notify(group* g) {
    atomic_fetch_add(&g->sequence, 1);
    syscall(SYS_futex, &g->sequence, FUTEX_WAKE, INT_MAX, 0, 0, 0);
}
static int poison(group* g, int e) {
    int z = 0;
    atomic_compare_exchange_strong(&g->fatal, &z, e);
    notify(g);
    return atomic_load(&g->fatal);
}
static int lock(group* g, uint64_t end) {
    int e = atomic_load(&g->fatal);
    if (e)
        return e;
    if (now_ns() >= end)
        return poison(g, ETIMEDOUT);
    struct timespec d = ts(end);
    e = pthread_mutex_clocklock(&g->mu, CLOCK_MONOTONIC, &d);
    if (e == EOWNERDEAD) {
        int f = poison(g, e);
        pthread_mutex_consistent(&g->mu);
        pthread_mutex_unlock(&g->mu);
        return f;
    }
    if (e)
        return poison(g, e);
    if ((e = atomic_load(&g->fatal))) {
        pthread_mutex_unlock(&g->mu);
        return e;
    }
    return 0;
}
static int fail(group* g, int e) {
    int f = poison(g, e);
    pthread_mutex_unlock(&g->mu);
    return f;
}
static int64_t* bank(group* g, uint64_t gen) {
    return g->tail + 3 * (size_t)g->members + (gen & 1u) * g->width;
}
int vote_submit(group* g, uint64_t nonce, int rank, int64_t gen, const int64_t* in, unsigned n, uint64_t end) {
    if (nonce != g->nonce)
        return ESTALE;
    int e = lock(g, end);
    if (e)
        return e;
    if (gen < 0 || gen == INT64_MAX || (unsigned)rank >= g->members || !n || n > g->width || !in)
        return fail(g, EINVAL);
    int64_t *owner = &g->tail[g->members + (size_t)rank], *pending = &g->tail[2 * (size_t)g->members + rank];
    if ((*owner && *owner != getpid()) || *pending || g->tail[rank] != gen || g->gen != (uint64_t)gen || (g->arrived && g->fields != n))
        return fail(g, EPROTO);
    if (!*owner)
        for (unsigned r = 0; r < g->members; r++)
            if (g->tail[g->members + (size_t)r] == getpid())
                return fail(g, EPROTO);
    *owner = getpid();
    *pending = n;
    int64_t* out = bank(g, gen);
    if (!g->arrived) {
        g->fields = n;
        memcpy(out, in, n * sizeof(*in));
    } else
        for (unsigned i = 0; i < n; i++)
            if (in[i] < out[i])
                out[i] = in[i];
    if (++g->arrived == g->members) {
        g->arrived = 0;
        ++g->gen;
        notify(g);
    }
    return pthread_mutex_unlock(&g->mu);
}
int vote_wait(group* g, uint64_t nonce, int rank, int64_t gen, int64_t* out, unsigned n, uint64_t end) {
    if (nonce != g->nonce)
        return ESTALE;
    for (;;) {
        int e = lock(g, end);
        if (e)
            return e;
        if ((unsigned)rank >= g->members || !out || !n || g->tail[g->members + (size_t)rank] != getpid() || g->tail[rank] != gen ||
            g->tail[2 * (size_t)g->members + rank] != n)
            return fail(g, EPROTO);
        if (g->gen == (uint64_t)gen + 1) {
            memcpy(out, bank(g, gen), n * sizeof(*out));
            g->tail[rank]++;
            g->tail[2 * (size_t)g->members + rank] = 0;
            return pthread_mutex_unlock(&g->mu);
        }
        if (g->gen != (uint64_t)gen)
            return fail(g, EPROTO);
        uint32_t seen = atomic_load(&g->sequence);
        pthread_mutex_unlock(&g->mu);
        uint64_t now = now_ns();
        if (now >= end)
            return poison(g, ETIMEDOUT);
        struct timespec rem = ts(end - now);
        long r = syscall(SYS_futex, &g->sequence, FUTEX_WAIT, seen, &rem, 0, 0);
        if (r < 0 && errno != EAGAIN && errno != EINTR)
            return poison(g, errno);
    }
}
#ifdef UNIT_FAULT
void hold_and_die(group* g, int readyfd) {
    if (!pthread_mutex_lock(&g->mu)) {
        _exit(write(readyfd, "!", 1) == 1 ? 37 : 39);
    }
    _exit(38);
}
void hold_and_stop(group* g, int readyfd) {
    if (!pthread_mutex_lock(&g->mu) && write(readyfd, "!", 1) == 1)
        raise(SIGSTOP);
    _exit(39);
}
#endif
