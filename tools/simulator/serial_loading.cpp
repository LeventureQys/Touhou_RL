// Cooperative loader scheduling for deterministic shadow campaigns.
// The worker runs until its next existing Sleep boundary, then pauses while
// one normal main-thread frame runs. No gameplay state or counters are changed.
#include <pthread.h>
#include "rlharness/rlharness.hpp"

namespace {
pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
bool active = false, paused = false, permit = false;
pthread_t worker;
}

bool SimSerialEnabled() { return th08::modern::rlharness::ShadowRequested(); }

void SimSerialReserve() {
    pthread_mutex_lock(&mutex);
    active = true; paused = true; permit = false;
    pthread_mutex_unlock(&mutex);
}

void SimSerialBegin() {
    pthread_mutex_lock(&mutex);
    worker = pthread_self();
    while (!permit) pthread_cond_wait(&changed, &mutex);
    permit = false; paused = false;
    pthread_mutex_unlock(&mutex);
}

void SimSerialFinish() {
    pthread_mutex_lock(&mutex);
    active = false; paused = true;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&mutex);
}

bool SimSerialSleep() {
    pthread_mutex_lock(&mutex);
    if (!active || !pthread_equal(worker, pthread_self())) {
        pthread_mutex_unlock(&mutex);
        return false;
    }
    paused = true;
    pthread_cond_broadcast(&changed);
    while (!permit) pthread_cond_wait(&changed, &mutex);
    permit = false; paused = false;
    pthread_mutex_unlock(&mutex);
    return true;
}

void SimSerialFrameFinished() {
    pthread_mutex_lock(&mutex);
    if (active) {
        paused = false; permit = true;
        pthread_cond_broadcast(&changed);
        while (active && !paused) pthread_cond_wait(&changed, &mutex);
    }
    pthread_mutex_unlock(&mutex);
}
