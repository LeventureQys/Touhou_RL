"""Current-state risk forecasts with measured input delay and past laser motion."""

import math
import numpy as np

from tools.rl.v904_logic_learning import VELOCITY
from touhou_rl.training_arena.custom_lasers import CustomLaser,read_custom_lasers,custom_path_margin
from touhou_rl.v400.teacher.engine import ENEMY_FLAG_BOSS
from touhou_rl.v400.teacher.geometry import enemy_boxes,laser_rectangle,laser_half_thickness


class MotionTracker:
    def __init__(self):
        self.previous={};self.frame=None;self.rows=[]

    def observe(self,frame,beams):
        if frame==self.frame:return self.rows
        elapsed=frame-self.frame if self.frame is not None else 0
        rows=[]
        for beam in beams:
            old=self.previous.get((beam.kind,beam.slot))
            velocity=np.zeros(2,np.float32);angular=0.
            if old and 0<elapsed<=4 and np.linalg.norm(np.array(beam.origin)-old.origin)<64:
                velocity=(np.array(beam.origin)-old.origin)/elapsed
                angular=float(np.clip(((beam.angle-old.angle+math.pi)%(2*math.pi)-math.pi)/elapsed,-.05,.05))
            rows.append((beam,velocity,angular))
        self.previous={(beam.kind,beam.slot):beam for beam in beams};self.frame=frame;self.rows=rows
        return rows


def action_observations(env,state,world,physical,recipe,cooldown,previous,use_custom):
    player,positions,velocity,radius=physical
    times=np.array((1,2,4,8,12,16,24,32,48),np.float32)
    times=times[times<=recipe.horizon]
    first=player+VELOCITY[previous//4]
    first[0]=np.clip(first[0],8,376);first[1]=np.clip(first[1],16,432)
    paths=first+VELOCITY[:,None]*(times[None,:,None]-1)
    paths[...,0].clip(8,376,out=paths[...,0]);paths[...,1].clip(16,432,out=paths[...,1])
    margin=np.full(18,24.,np.float32)
    if len(positions):
        predicted=positions[None]+times[:,None,None]*velocity
        gaps=(np.abs(paths[:,:,None]-predicted[None])-radius[None,None,:,None]-1.825).max(-1)
        margin=gaps.min((1,2)).clip(-12,24)
    bodies=enemy_boxes(world.enemies)
    if len(bodies):
        gap=np.maximum(bodies.mins[None,None]-paths[:,:,None],paths[:,:,None]-bodies.maxs[None,None]).max(-1)-1.825
        margin=np.minimum(margin,gap.min((1,2)))
    beams=[];dtype=np.dtype("float32")
    for beam in world.lasers:
        if beam.in_use==0 or not beam.carries_hitbox:continue
        ox,oy,cx,half_length=laser_rectangle(beam,dtype)
        beams.append(CustomLaser(beam.slot,-1,(cx,oy),(2*half_length,2*laser_half_thickness(beam,dtype)),(ox,oy),beam.angle))
    if use_custom:beams.extend(read_custom_lasers(env))
    tracker=getattr(env,"phase_motion_tracker",None)
    if tracker is None:tracker=MotionTracker();env.phase_motion_tracker=tracker
    margin=np.minimum(margin,custom_path_margin(paths,times,tracker.observe(env.frames,beams)))
    bosses=[enemy for enemy in world.enemies if enemy.flags1&ENEMY_FLAG_BOSS and 0<enemy.life<2**31]
    target_x=(bosses[0].world_position or bosses[0].position)[0] if bosses else 192.
    distance=(np.abs(paths[:,-1]-np.array((target_x,recipe.target_y)))*np.array((1.,.7))).sum(-1)
    focus=np.array([1.]*9+[0.]*9,np.float32)
    observations=np.column_stack(((margin-recipe.margin).clip(-12,16)/16,distance/448,focus)).astype(np.float32)
    utility=(margin-recipe.margin).clip(-12,16)-recipe.aim*distance-.12*focus
    return np.r_[observations.ravel(),np.float32(cooldown/32)],utility.astype(np.float32)
