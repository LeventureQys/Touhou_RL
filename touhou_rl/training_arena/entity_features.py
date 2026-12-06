"""Current entity ages and types omitted from the compact geometric policy."""

import numpy as np

from touhou_rl.v400.teacher.engine import ENEMY_FLAG_BOSS

ENTITY_FEATURES=120


def entity_features(state,world):
    player=np.array([state["player_x"],state["player_y"]],np.float32)
    bullets=[b for b in world.bullets if b.lethal and b.half_width is not None]
    nearest=np.zeros((20,2),np.float32);approaching=np.zeros((12,2),np.float32)
    if bullets:
        positions=np.array([b.position[:2] for b in bullets],np.float32)
        velocities=np.array([b.velocity for b in bullets],np.float32)
        delta=positions-player
        close=np.argsort((delta**2).sum(-1),kind="stable")[:20]
        future=delta[None]+np.array([0,8,16,24],np.float32)[:,None,None]*velocities
        approach=np.argsort((future**2).sum(-1).min(0),kind="stable")[:12]
        values=np.array([[np.clip(b.timer,-2400,2400)/600,b.color/32] for b in bullets],np.float32)
        nearest[:len(close)]=values[close];approaching[:len(approach)]=values[approach]
    lasers=np.zeros((8,6),np.float32)
    ordered=sorted(world.lasers,key=lambda b:(b.position[0]-player[0])**2+(b.position[1]-player[1])**2)[:8]
    for i,b in enumerate(ordered):
        values=[b.state/2,b.timer/600,*[(getattr(b,key,None) or 0)/600 for key in ("start_time","hitbox_start_time","duration","hitbox_end_delay")]]
        lasers[i]=np.clip(values,-8,8)
    enemies=np.zeros((4,2),np.float32)
    ordered=sorted(world.enemies,key=lambda e:(not bool(e.flags1&ENEMY_FLAG_BOSS),-max(0,e.life)))[:4]
    for i,e in enumerate(ordered):
        timer=max(0,e.timer)
        enemies[i]=[min(timer,24000)/2400,np.log1p(timer)/10]
    values=np.r_[nearest.ravel(),approaching.ravel(),lasers.ravel(),enemies.ravel()].astype(np.float32)
    assert values.shape==(ENTITY_FEATURES,) and np.isfinite(values).all()
    return values
