#include "custom_lasers.hpp"
#include "rlharness/rlharness.hpp"
#include <cstdio>
#include <cstring>

namespace {
struct Rectangle {
    unsigned kind;
    float cx, cy, sx, sy, ox, oy, angle;
};
Rectangle rectangles[1024];
struct Hit { Rectangle geometry; float px, py; };
Hit hits[1024];
unsigned hitCount = 0;
unsigned count = 0;
bool overflow = false;
unsigned long long observedFrame = 0;
unsigned Bits(float value) {
    unsigned result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
}

void SimClearCustomLasers() {
    count = 0;
    hitCount = 0;
    overflow = false;
    observedFrame = th08::modern::rlharness::FrameCount() + 1;
}

void SimRecordCustomLaser(unsigned kind, const float *center,
                          const float *size, const float *origin, float angle) {
    if (count == 1024) { overflow = true; return; }
    Rectangle &row = rectangles[count++];
    row = {kind, center[0], center[1], size[0], size[1],
           origin[0], origin[1], angle};
}

bool SimReadCustomLaser(unsigned index, unsigned *kind, float *geometry) {
    if (index >= count || overflow) return false;
    const Rectangle &r=rectangles[index]; *kind=r.kind;
    const float values[7]={r.cx,r.cy,r.sx,r.sy,r.ox,r.oy,r.angle};
    std::memcpy(geometry,values,sizeof(values)); return true;
}

void HandleSimCustomLasers(char *args) {
    FILE *output=th08::modern::rlharness::SimObserverOutput();
    if (args && args[0]) {
        std::fprintf(output,"ERR simcustom-no-arguments\n");
    } else if (overflow) {
        std::fprintf(output,"ERR simcustom-overflow\n");
    } else {
        std::fprintf(output,"OK simcustom=1 frame=%llu observed_frame=%llu count=%u rectangles=",
                    th08::modern::rlharness::FrameCount(), observedFrame, count);
        for (unsigned i = 0; i < count; ++i) {
            const Rectangle &r = rectangles[i];
            std::fprintf(output,"%s%u:%u:%08x:%08x:%08x:%08x:%08x:%08x:%08x", i ? "," : "",
                        i, r.kind, Bits(r.cx), Bits(r.cy), Bits(r.sx), Bits(r.sy),
                        Bits(r.ox), Bits(r.oy), Bits(r.angle));
        }
        std::fprintf(output,"\n");
    }
    std::fflush(output);
}

void SimRecordNativeHit(unsigned kind, const float *center, const float *size,
                        const float *origin, float angle, const float *player) {
    if (hitCount == 1024) { overflow = true; return; }
    hits[hitCount++] = {{kind, center[0], center[1], size[0], size[1],
                         origin[0], origin[1], angle}, player[0], player[1]};
}

void HandleSimNativeHits(char *args) {
    FILE *output=th08::modern::rlharness::SimObserverOutput();
    if ((args && args[0]) || overflow) {
        std::fprintf(output,"ERR simhit-invalid-or-overflow\n");
    } else {
        std::fprintf(output,"OK simhit=1 frame=%llu count=%u hits=", th08::modern::rlharness::FrameCount(), hitCount);
        for (unsigned i=0; i<hitCount; ++i) {
            const Hit &h=hits[i]; const Rectangle &r=h.geometry;
            std::fprintf(output,"%s%u:%08x:%08x:%08x:%08x:%08x:%08x:%08x:%08x:%08x", i ? "," : "", r.kind,
                        Bits(r.cx),Bits(r.cy),Bits(r.sx),Bits(r.sy),Bits(r.ox),Bits(r.oy),Bits(r.angle),Bits(h.px),Bits(h.py));
        }
        std::fprintf(output,"\n");
    }
    std::fflush(output);
}
