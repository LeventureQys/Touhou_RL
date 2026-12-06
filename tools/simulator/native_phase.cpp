#include "native_phase.hpp"
#include "sim_batch.hpp"
#include "rlharness/rlharness.hpp"
#include "BulletManager.hpp"
#include "EnemyManager.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
float Bound(double value) { return (float)std::max(-8.,std::min(8.,value)); }
float Square(float value) { volatile float exponent=2.f;return std::pow(value,exponent); }
}

bool SimEncodePhaseFeatures(float *out) {
    using namespace th08;
    using namespace th08::modern::rlharness;
    unsigned fields[25];if (!out || !CopySimFields(fields)) return false;
    std::fill(out,out+128,0.f);
    std::vector<const Enemy *> enemies;
    for (unsigned slot=0;slot<481;++slot) {
        const Enemy &enemy=g_EnemyManager.enemies[slot];
        if (enemy.flags1&ENEMY_FLAG_ACTIVE) enemies.push_back(&enemy);
    }
    std::stable_sort(enemies.begin(),enemies.end(),[](const Enemy *a,const Enemy *b) {
        bool ab=(a->flags1&ENEMY_FLAG_BOSS)!=0,bb=(b->flags1&ENEMY_FLAG_BOSS)!=0;
        return ab!=bb?ab>bb:(unsigned)a->life>(unsigned)b->life;
    });
    for (unsigned i=0;i<std::min(enemies.size(),(size_t)4);++i) {
        const Enemy &e=*enemies[i];
        // Owned storage only. Never dereference instruction/callback pointers
        // or the optional active/child context, including around stage unload.
        const EnemyEclContext &context=e.mainEclContextStorage;
        float *values=out+i*24;double maximum=std::max(1,e.maxLife);
        values[0]=1;values[1]=(e.flags1&ENEMY_FLAG_BOSS)!=0;
        values[2]=Bound(e.life/maximum);values[3]=Bound((double)e.maxLife/60000);
        values[4]=Bound(e.phaseStartingLife/maximum);
        values[5]=Bound((double)e.bossTimer.current/3600);
        values[6]=Bound((double)context.time.current/3600);
        values[7]=Bound((double)context.secondaryTime.current/3600);
        values[8]=Bound((double)context.subId/512);
        values[9]=Bound((double)e.mainEclCallStackDepth/16);
        values[10]=Bound((double)e.shootIntervalTimer.current/600);
        values[11]=Bound((double)e.shootIntervalFrames/600);
        values[12]=Bound((double)e.timer3318.current/24000);
        values[13]=Bound((double)e.phaseEndTimeRemainingSeconds/120);
        values[14]=context.perFrameCallback!=nullptr;
        values[15]=context.currentInstr!=nullptr;
        for (unsigned j=0;j<4;++j) {
            double angle=(double)context.time.current/(16u<<j);
            values[16+j*2]=(float)std::sin(angle);values[17+j*2]=(float)std::cos(angle);
        }
    }
    float px,py;std::memcpy(&px,fields+10,4);std::memcpy(&py,fields+11,4);
    struct Beam { unsigned slot;float distance; };
    std::vector<Beam> beams;
    for (unsigned slot=0;slot<256;++slot) {
        const Laser &beam=g_BulletManager.lasers[slot];
        if (beam.inUse) beams.push_back({slot,Square(beam.position.x-px)+Square(beam.position.y-py)});
    }
    std::stable_sort(beams.begin(),beams.end(),[](const Beam&a,const Beam&b){return a.distance<b.distance;});
    for (unsigned i=0;i<std::min(beams.size(),(size_t)8);++i) {
        const Laser &beam=g_BulletManager.lasers[beams[i].slot];float *values=out+96+i*3;
        values[0]=Bound((double)beam.state/2);values[1]=Bound((double)beam.timer.current/600);
        values[2]=Bound((double)beam.hitboxStartTime/600);
    }
    out[120]=Bound((double)fields[18]/20000);out[121]=Bound((double)fields[19]/10000);
    out[122]=Bound((double)fields[17]/1000);out[123]=Bound((double)fields[21]/500000);
    out[124]=Bound((double)fields[5]/1000);out[125]=Bound((double)fields[3]/100000);
    out[126]=Bound((double)g_EnemyManager.timer.current/100000);out[127]=Bound((double)enemies.size()/32);
    for (unsigned i=0;i<128;++i) if (!std::isfinite(out[i])) return false;
    return true;
}
