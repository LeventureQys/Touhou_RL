// Batched input transport for the locally installed, MIT-licensed engine.
#include "sim_batch.hpp"
#include "rlharness/rlharness.hpp"
#include "GameManager.hpp"
#include "Supervisor.hpp"
#include <stdio.h>
#include <time.h>
#include <vector>
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace th08 { namespace modern { namespace rlharness {
void HandleSimStatus(char *) {
    const bool globals = g_GameManager.globals != NULL;
    printf("OK simstatus=1 frame=%llu stage=%d supervisor=%d setup=%u "
           "transition=%u cleared=%u retry_menu=%u practice=%u retries=%d "
           "route=%u clock=%d next=%d globals=%u\n",
           FrameCount(), (int)g_GameManager.currentStage, (int)g_Supervisor.curState,
           (unsigned)g_GameManager.gameplaySetupState,
           (unsigned)g_GameManager.flags.stageTransitionState,
           (unsigned)g_GameManager.flags.gameCleared,
           g_GameManager.showRetryMenu ? 1u : 0u,
           (unsigned)g_GameManager.flags.isPracticeMode,
           globals ? (int)g_GameManager.globals->numRetries : -1,
           (unsigned)g_GameManager.flags.finalStageRoute,
           globals ? (int)g_GameManager.globals->clockTime : -1,
           (int)g_GameManager.nextSupervisorState, globals ? 1u : 0u);
    fflush(stdout);
}
namespace {
struct InputSpan { unsigned mask, count; };
unsigned long long Micros() {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (unsigned long long)now.tv_sec * 1000000ULL + now.tv_nsec / 1000ULL;
}
}

void HandleSimSequence(char *args) {
    char source[2048], target[2048], extra;
    if (!IsShadowRole() || sscanf(args, "%2047s %2047s %c", source, target, &extra) != 2) {
        printf("ERR simseq-usage shadow-only SIMSEQ input-rle output-hashes\n");
        fflush(stdout);
        return;
    }
    FILE *input = fopen(source, "r");
    if (!input) { printf("ERR simseq-input\n"); fflush(stdout); return; }
    std::vector<InputSpan> spans;
    unsigned long long requested = 0;
    char line[128];
    bool valid = true;
    while (fgets(line, sizeof(line), input)) {
        InputSpan span;
        if (sscanf(line, "%u %u %c", &span.mask, &span.count, &extra) != 2 ||
            span.mask > 65535 || span.count == 0 || span.count > 100000 ||
            requested + span.count > 10000000) {
            valid = false;
            break;
        }
        requested += span.count;
        spans.push_back(span);
    }
    fclose(input);
    if (!valid || spans.empty()) {
        printf("ERR simseq-invalid-input\n"); fflush(stdout); return;
    }
    FILE *output = fopen(target, "wbx");
    if (!output) { printf("ERR simseq-output-must-be-new\n"); fflush(stdout); return; }
    const unsigned long long begin = Micros();
    unsigned long long advanced = 0;
    bool exited = false, writeOk = true;
    for (size_t i = 0; i < spans.size() && !exited && writeOk; ++i) {
        SetMask((u16)spans[i].mask);
        for (unsigned frame = 0; frame < spans[i].count; ++frame) {
            if (!PumpOneFrame()) { exited = true; break; }
            const RlU64 hash = CurrentStateHash();
            if (fwrite(&hash, sizeof(hash), 1, output) != 1) { writeOk = false; break; }
            ++advanced;
        }
    }
    if (fclose(output) != 0) writeOk = false;
    const unsigned long long elapsed = Micros() - begin;
    if (!writeOk) { printf("ERR simseq-write\n"); fflush(stdout); return; }
    printf("OK simseq=1 requested=%llu advanced=%llu frame=%llu hash=%016llx "
           "stage=%u exit=%u game_over=%u micros=%llu\n",
           requested, advanced, FrameCount(), CurrentStateHash(),
           g_GameManager.currentStage, exited ? 1u : 0u,
           g_GameManager.showRetryMenu ? 1u : 0u, elapsed);
    fflush(stdout);
}

void HandleSimShared(char *args) {
    char path[2048], extra;
    if (!IsShadowRole() || sscanf(args, "%2047s %c", path, &extra) != 1) {
        printf("ERR simshm-usage shadow-only SIMSHM shared-file\n"); fflush(stdout); return;
    }
    const int fd = open(path, O_RDWR);
    struct stat metadata;
    if (fd < 0 || fstat(fd, &metadata) != 0 || metadata.st_size != 4096) {
        if (fd >= 0) close(fd);
        printf("ERR simshm-file\n"); fflush(stdout); return;
    }
    unsigned *memory = (unsigned *)mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (memory == MAP_FAILED) { printf("ERR simshm-map\n"); fflush(stdout); return; }
    memory[8] = CopySimFields(memory + 16) ? 1 : 0;
    const RlU64 initialHash = CurrentStateHash();
    memory[10] = (unsigned)initialHash;
    memory[11] = (unsigned)(initialHash >> 32);
    __atomic_store_n(memory + 48, 1u, __ATOMIC_RELEASE);
    printf("OK simshm=1 bytes=4096\n"); fflush(stdout);
    unsigned previous = 0;
    while (true) {
        unsigned sequence = __atomic_load_n(memory, __ATOMIC_ACQUIRE);
        while (sequence == previous) {
            syscall(SYS_futex, memory, FUTEX_WAIT, previous, NULL, NULL, 0);
            sequence = __atomic_load_n(memory, __ATOMIC_ACQUIRE);
        }
        const unsigned operation = memory[2];
        bool exited = false;
        unsigned advanced = 0;
        if (operation == 1 && memory[3] <= 65535 && memory[4] > 0 && memory[4] <= 100000) {
            SetMask((u16)memory[3]);
            for (unsigned i = 0; i < memory[4]; ++i) {
                if (!PumpOneFrame()) { exited = true; break; }
                ++advanced;
            }
        }
        memory[5] = advanced;
        memory[6] = exited ? 1u : 0u;
        memory[7] = g_GameManager.showRetryMenu ? 1u : 0u;
        memory[8] = CopySimFields(memory + 16) ? 1u : 0u;
        const RlU64 hash = CurrentStateHash();
        memory[10] = (unsigned)hash;
        memory[11] = (unsigned)(hash >> 32);
        memory[12] = (unsigned)FrameCount();
        memory[13] = (unsigned)(FrameCount() >> 32);
        previous = sequence;
        __atomic_store_n(memory + 1, sequence, __ATOMIC_RELEASE);
        syscall(SYS_futex, memory + 1, FUTEX_WAKE, 1, NULL, NULL, 0);
        if (operation == 2) break;
    }
    munmap(memory, 4096);
}
}}}
