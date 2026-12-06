#pragma once
#include <cstdio>

namespace th08 { namespace modern { namespace rlharness {
FILE *SimObserverOutput();
}}}

// Read-only observations of ECL-owned collision rectangles, outside Laser[].
void SimClearCustomLasers();
void SimRecordCustomLaser(unsigned kind, const float *center,
                          const float *size, const float *origin, float angle);
void HandleSimCustomLasers(char *args);
void SimRecordNativeHit(unsigned kind, const float *center, const float *size,
                        const float *origin, float angle, const float *player);
void HandleSimNativeHits(char *args);
bool SimReadCustomLaser(unsigned index, unsigned *kind, float *geometry);
