#include "native_features.hpp"
#include "custom_lasers.hpp"
#include "sim_batch.hpp"
#include "rlharness/rlharness.hpp"
#include "BulletManager.hpp"
#include "EnemyManager.hpp"
#include "GameManager.hpp"
#include "Supervisor.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using namespace th08;
using namespace th08::modern::rlharness;
float Clip(float x,float a,float b) { return std::min(b,std::max(a,x)); }
float Float(unsigned x) { float value; std::memcpy(&value,&x,4); return value; }
unsigned Bits(float x) { unsigned value; std::memcpy(&value,&x,4); return value; }
float ScalarSquare(float x) {
    // NumPy scalar **2 calls powf, which can differ by one ULP from x*x.
    // Keep the exponent runtime-valued so the compiler preserves that call.
    volatile float exponent=2.f;
    return std::pow(x,exponent);
}
const float kVelocity[18][2]={
    {0,0},{0,-4},{2.8284270763397217f,-2.8284270763397217f},{4,0},
    {2.8284270763397217f,2.8284270763397217f},{0,4},{-2.8284270763397217f,2.8284270763397217f},
    {-4,0},{-2.8284270763397217f,-2.8284270763397217f},
    {0,0},{0,-2},{1.4142135381698608f,-1.4142135381698608f},{2,0},
    {1.4142135381698608f,1.4142135381698608f},{0,2},{-1.4142135381698608f,1.4142135381698608f},
    {-2,0},{-1.4142135381698608f,-1.4142135381698608f}};
struct Ball { unsigned slot; float x,y,vx,vy,r,near,approach; };
struct Body { unsigned slot; const Enemy *value; float distance; };
struct Ray {
    unsigned slot; int kind;
    float cx,cy,sx,sy,ox,oy,angle;
    double vx=0,vy=0; float angular=0;
};
std::vector<Ray> previousRays,currentRays;
unsigned long long rayFrame=std::numeric_limits<unsigned long long>::max();
bool Damageable(const Laser &b) {
    if (!b.inUse) return false;
    if (b.state==0) return b.timer.current>=b.hitboxStartTime;
    if (b.state==1) return true;
    if (b.state==2) return b.timer.current<b.hitboxEndDelay;
    return false;
}
Ray OrdinaryRay(unsigned slot,const Laser &b) {
    float length=b.endOffset-b.startOffset;
    float half=b.startOffset<=0 ? length/2 : (length*.7f)/2;
    return {slot,-1,b.position.x+b.startOffset+length/2,b.position.y,
            half*2,b.width/2,b.position.x,b.position.y,b.angle};
}
void UpdateRays(const std::vector<Ray> &rays) {
    const auto frame=FrameCount();
    if (frame==rayFrame) return;
    currentRays=rays;
    const auto elapsed=frame>rayFrame ? frame-rayFrame : 0;
    for (Ray &ray:currentRays) {
        for (const Ray &old:previousRays) {
            if (old.kind!=ray.kind || old.slot!=ray.slot) continue;
            double dx=(double)ray.ox-old.ox,dy=(double)ray.oy-old.oy;
            if (elapsed>0 && elapsed<=4 && std::sqrt(dx*dx+dy*dy)<64) {
                ray.vx=dx/elapsed;ray.vy=dy/elapsed;
                const double pi=3.14159265358979323846;
                double difference=std::fmod((double)ray.angle-old.angle+pi,2*pi);
                if (difference<0) difference+=2*pi;
                ray.angular=(float)std::max(-.05,std::min(.05,(difference-pi)/elapsed));
            }
            break;
        }
    }
    previousRays=rays;rayFrame=frame;
}
}

bool SimEncodeObservation(unsigned previous,unsigned cooldown,unsigned horizon,
                          float safetyMargin,float aim,float targetY,unsigned mode,
                          float *out) {
    using namespace th08;
    using namespace th08::modern::rlharness;
    unsigned fields[25];
    if (previous>=72 || horizon<2 || horizon>48 || !CopySimFields(fields) || !out) return false;
    std::fill(out,out+394,0.f);
    float px=Float(fields[10]),py=Float(fields[11]);
    std::vector<Ball> balls;
    std::vector<const Enemy *> enemies;
    std::vector<Body> bodies;
    std::vector<unsigned> lasers;
    for (unsigned i=0;i<0x601;++i) {
        const Bullet &b=g_BulletManager.bullets[i];
        if (b.state!=BULLET_STATE_FIRED || b.collisionDisabled) continue;
        float dx=b.position.x-px,dy=b.position.y-py;
        float approach=dx*dx+dy*dy;
        for (float t:{8.f,16.f,24.f}) {
            float x=dx+t*b.velocity.x,y=dy+t*b.velocity.y;
            approach=std::min(approach,x*x+y*y);
        }
        balls.push_back({i,b.position.x,b.position.y,b.velocity.x,b.velocity.y,
                         b.sprites.collisionSize.x/2,dx*dx+dy*dy,approach});
    }
    for (unsigned i=0;i<481;++i) {
        const Enemy &e=g_EnemyManager.enemies[i];
        if (!(e.flags1&1)) continue;
        enemies.push_back(&e);
        if (e.flags1&4) {
            float dx=e.worldPosition.x-px,dy=e.worldPosition.y-py;
            bodies.push_back({i,&e,ScalarSquare(dx)+ScalarSquare(dy)});
        }
    }
    for (unsigned i=0;i<256;++i) if (g_BulletManager.lasers[i].inUse) lasers.push_back(i);
    out[0]=px/384;out[1]=py/448;out[2]=Float(fields[7])/4;
    out[3]=Float(fields[8])/8;out[4]=Float(fields[9])/128;out[5]=Float(fields[6])/4;
    out[6]=(float)((double)std::min(fields[0],24000u)/24000);
    out[7]=(float)((double)fields[4]/1000000);
    for (unsigned i=0;i<4;++i) out[8+i]=fields[13]==i ? 1.f:0.f;
    out[12]=(float)((double)previous/71);out[13]=(float)((double)std::min(balls.size(),(size_t)500)/500);
    out[14]=(float)((double)lasers.size()/16);out[15]=(float)((double)std::min(enemies.size(),(size_t)32)/32);
    unsigned phase=(fields[0]/4+1)%24;out[16]=(float)((double)phase/24);out[17]=phase==0;
    out[18]=(float)std::sin((double)fields[0]/32);out[19]=(float)std::cos((double)fields[0]/32);
    std::vector<Ball> ordered=balls;
    std::stable_sort(ordered.begin(),ordered.end(),[](const Ball&a,const Ball&b){return a.near<b.near;});
    auto WriteBall=[&](unsigned offset,const Ball &b) {
        out[offset]=(b.x-px)/192;out[offset+1]=(b.y-py)/192;
        out[offset+2]=b.vx/6;out[offset+3]=b.vy/6;out[offset+4]=b.r/12;out[offset+5]=1;
    };
    for (unsigned i=0;i<std::min(ordered.size(),(size_t)20);++i) WriteBall(20+i*6,ordered[i]);
    std::vector<const Enemy *> targets=enemies;
    std::stable_sort(targets.begin(),targets.end(),[](const Enemy *a,const Enemy *b) {
        bool ab=(a->flags1&ENEMY_FLAG_BOSS)!=0,bb=(b->flags1&ENEMY_FLAG_BOSS)!=0;
        // The legacy ENEMIES wire exports life as unsigned, including the
        // negative sentinel used by invulnerable script entities.
        return ab!=bb ? ab>bb : (unsigned)a->life>(unsigned)b->life;
    });
    for (unsigned i=0;i<std::min(targets.size(),(size_t)4);++i) {
        const Enemy &e=*targets[i];unsigned at=140+i*5;
        out[at]=(float)(((double)e.worldPosition.x-px)/384);out[at+1]=(float)(((double)e.worldPosition.y-py)/448);
        out[at+2]=(float)((double)std::min((unsigned)e.life,60000u)/60000);
        out[at+3]=(e.flags1&ENEMY_FLAG_BOSS)!=0;out[at+4]=1;
    }
    if (fields[1]<9) out[160+fields[1]]=1;
    out[169]=(float)((double)std::min(fields[3],24000u)/24000);out[170]=(float)((double)fields[20]/12);
    ordered=balls;
    std::stable_sort(ordered.begin(),ordered.end(),[](const Ball&a,const Ball&b){return a.approach<b.approach;});
    for (unsigned i=0;i<std::min(ordered.size(),(size_t)12);++i) WriteBall(171+i*6,ordered[i]);
    float laserDistance[256];
    for (unsigned slot:lasers) {
        const Laser &beam=g_BulletManager.lasers[slot];
        float dx=beam.position.x-px,dy=beam.position.y-py;
        laserDistance[slot]=ScalarSquare(dx)+ScalarSquare(dy);
    }
    std::stable_sort(lasers.begin(),lasers.end(),[&](unsigned a,unsigned b) {
        // NumPy 2 scalar keys round each subtraction, square and addition to
        // float32. Using double here can reorder equal-distance beams.
        return laserDistance[a]<laserDistance[b];
    });
    for (unsigned i=0;i<std::min(lasers.size(),(size_t)8);++i) {
        const Laser &b=g_BulletManager.lasers[lasers[i]];unsigned at=243+i*9;
        out[at]=(float)(((double)b.position.x-px)/384);out[at+1]=(float)(((double)b.position.y-py)/448);
        out[at+2]=(float)std::sin((double)b.angle);out[at+3]=(float)std::cos((double)b.angle);
        out[at+4]=(float)((double)b.startOffset/448);out[at+5]=(float)((double)b.endOffset/448);
        out[at+6]=b.currentWidth/32;out[at+7]=Damageable(b);out[at+8]=1;
    }
    std::stable_sort(bodies.begin(),bodies.end(),[](const Body&a,const Body&b){return a.distance<b.distance;});
    for (unsigned i=0;i<std::min(bodies.size(),(size_t)4);++i) {
        const Enemy &e=*bodies[i].value;unsigned at=315+i*6;
        out[at]=(float)(((double)e.worldPosition.x-px)/384);out[at+1]=(float)(((double)e.worldPosition.y-py)/448);
        out[at+2]=(float)((double)e.hitboxDimensions.x/384);out[at+3]=(float)((double)e.hitboxDimensions.y/448);
        out[at+4]=out[at+5]=1;
    }
    const bool phased=(mode&1) && fields[1]>=3;
    std::vector<float> times;
    for (unsigned t:{1u,2u,4u,8u,12u,16u,24u,32u,48u}) if (t<=horizon && (phased || t!=1)) times.push_back((float)t);
    float paths[18][9][2];
    float firstX=Clip(px+kVelocity[previous/4][0],8,376),firstY=Clip(py+kVelocity[previous/4][1],16,432);
    for (unsigned c=0;c<18;++c) for (unsigned t=0;t<times.size();++t) {
        paths[c][t][0]=Clip((phased?firstX:px)+kVelocity[c][0]*(times[t]-(phased?1:0)),8,376);
        paths[c][t][1]=Clip((phased?firstY:py)+kVelocity[c][1]*(times[t]-(phased?1:0)),16,432);
    }
    float margins[18];std::fill(margins,margins+18,24.f);
    for (unsigned c=0;c<18;++c) for (unsigned t=0;t<times.size();++t) {
        for (const Ball &b:balls) {
            float x=b.x+times[t]*b.vx,y=b.y+times[t]*b.vy;
            float gap=std::max(std::abs(paths[c][t][0]-x)-b.r-1.825f,std::abs(paths[c][t][1]-y)-b.r-1.825f);
            margins[c]=std::min(margins[c],Clip(gap,-12,24));
        }
        for (const Body &body:bodies) {
            const Enemy &e=*body.value;
            if (e.flags1&((1u<<4)|(1u<<5)|(1u<<11))) continue;
            float hx=(float)((double)e.hitboxDimensions.x/3),hy=(float)((double)e.hitboxDimensions.y/3);
            float x=paths[c][t][0],y=paths[c][t][1];
            float gap=std::max(std::max(e.worldPosition.x-hx-x,x-(e.worldPosition.x+hx)),std::max(e.worldPosition.y-hy-y,y-(e.worldPosition.y+hy)))-1.825f;
            margins[c]=std::min(margins[c],gap);
        }
    }
    std::vector<Ray> rays;
    for (unsigned slot=0;slot<256;++slot) {
        const Laser &b=g_BulletManager.lasers[slot];if (Damageable(b)) rays.push_back(OrdinaryRay(slot,b));
    }
    if (phased && (mode&2)) for (unsigned i=0;i<1024;++i) {
        unsigned kind;float g[7];if (!SimReadCustomLaser(i,&kind,g)) break;
        rays.push_back({i,(int)kind,g[0],g[1],g[2],g[3],g[4],g[5],g[6]});
    }
    if (phased) UpdateRays(rays);
    const auto &active=phased ? currentRays:rays;
    for (unsigned c=0;c<18;++c) {
        double best=24;
        // Indexed loop keeps each forecast paired with the corresponding ship path.
        for (const Ray &r:active) for (unsigned j=0;j<times.size();++j) {
            float t=times[j];
            if (phased) {
                double ox=r.ox+t*r.vx,oy=r.oy+t*r.vy,cx=r.cx+t*r.vx,cy=r.cy+t*r.vy;
                float angle=r.angle+t*r.angular,cs=std::cos(-angle),sn=std::sin(-angle);
                double dx=paths[c][j][0]-ox,dy=paths[c][j][1]-oy;
                double rx=ox+dx*cs-dy*sn,ry=oy+dx*sn+dy*cs;
                best=std::min(best,std::max(std::abs(rx-cx)-r.sx/2-1.825,std::abs(ry-cy)-r.sy/2-1.825));
            } else {
                float x=paths[c][j][0],y=paths[c][j][1];
                float lowX=x-1.825f,highX=x+1.825f,lowY=y-1.825f,highY=y+1.825f;
                float centerX=(lowX+highX)/2,centerY=(lowY+highY)/2;
                float hx=(highX-lowX)/2,hy=(highY-lowY)/2;
                float cs=(float)std::cos(-(double)r.angle),sn=(float)std::sin(-(double)r.angle);
                float dx=centerX-r.ox,dy=centerY-r.oy,rx=r.ox+dx*cs-dy*sn,ry=r.oy+dx*sn+dy*cs;
                if (std::abs(rx-r.cx)<=hx+r.sx/2 && std::abs(ry-r.cy)<=hy+r.sy/2) best=std::min(best,-6.);
            }
        }
        margins[c]=std::min(margins[c],(float)best);
    }
    double targetX=192;
    for (const Enemy *e:enemies) if ((e->flags1&ENEMY_FLAG_BOSS) && e->life>0) {targetX=e->worldPosition.x;break;}
    for (unsigned c=0;c<18;++c) {
        out[339+c*3]=Clip(margins[c]-safetyMargin,-12,16)/16;
        double distance=std::abs(paths[c][times.size()-1][0]-targetX)+.7*std::abs((double)paths[c][times.size()-1][1]-targetY);
        out[340+c*3]=(float)(distance/448);out[341+c*3]=c<9?1.f:0.f;
    }
    out[393]=(float)((double)cooldown/32);
    for (unsigned i=0;i<394;++i) if (!std::isfinite(out[i])) return false;
    return true;
}

void SimWriteNativeStatus(unsigned *out) {
    using namespace th08;
    out[0]=g_GameManager.currentStage;out[1]=g_Supervisor.curState;
    out[2]=g_GameManager.gameplaySetupState;out[3]=g_GameManager.flags.stageTransitionState;
    out[4]=g_GameManager.flags.gameCleared;out[5]=g_GameManager.showRetryMenu?1:0;
    out[6]=g_GameManager.flags.isPracticeMode;
    out[7]=g_GameManager.globals?(unsigned)g_GameManager.globals->numRetries:0xffffffffu;
    out[8]=g_GameManager.flags.finalStageRoute;
    out[9]=g_GameManager.globals?(unsigned)g_GameManager.globals->clockTime:0xffffffffu;
    out[10]=(unsigned)g_GameManager.nextSupervisorState;
    out[11]=g_GameManager.globals?1:0;
}

void HandleSimObservation(char *args) {
    unsigned previous,cooldown,horizon,mode;float margin,aim,targetY;char tail;
    FILE *output=th08::modern::rlharness::SimObserverOutput();float values[394];
    if (std::sscanf(args,"%u %u %u %f %f %f %u %c",&previous,&cooldown,&horizon,&margin,&aim,&targetY,&mode,&tail)!=7 ||
        !SimEncodeObservation(previous,cooldown,horizon,margin,aim,targetY,mode,values)) {
        std::fprintf(output,"ERR simobs-invalid\n");
    } else {
        std::fprintf(output,"OK simobs=1 frame=%llu count=394 values=",th08::modern::rlharness::FrameCount());
        for (unsigned i=0;i<394;++i) std::fprintf(output,"%s%08x",i?",":"",Bits(values[i]));
        std::fprintf(output,"\n");
    }
    std::fflush(output);
}
