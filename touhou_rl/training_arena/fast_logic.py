"""Persistent shared-memory state and observation transport for native builds."""

import numpy as np

from touhou_rl.training_arena.logic import LogicEnv


class FastLogicEnv(LogicEnv):
    """Optional native feature encoder; existing LogicEnv remains unchanged."""

    observation_size=394
    encoder_label='native394-v1'

    def _parameters(self,previous,cooldown,recipe,mode):
        if not 0<=previous<72 or not 0<=cooldown<=32:raise ValueError("invalid observation history")
        self.channel.words[49:52]=(previous,cooldown,recipe.horizon)
        self.channel.words[52:55]=np.array([recipe.margin,recipe.aim,recipe.target_y],dtype="<f4").view("<u4")
        self.channel.words[55]=mode

    def _observation(self):
        if self.channel.words[58]!=1 or self.channel.words[59]!=394:
            raise RuntimeError("native feature encoder unavailable or failed")
        values=self.channel.words[64:458].view("<f4").copy()
        if not np.isfinite(values).all():raise RuntimeError("native feature encoder returned nonfinite values")
        return values

    def observe(self,previous,cooldown,recipe,mode=3):
        self.prepare_step(0,1)
        self._parameters(previous,cooldown,recipe,mode)
        state,reply=self.channel.transact(mask=0,frames=0,operation=4)
        if int(reply["advanced"])!=0:raise RuntimeError("observation advanced the native game")
        return state,self._observation(),reply

    def fast_step(self,action,mask,cooldown,recipe,frames=2,mode=3):
        ticket=self.submit_fast_step(action,mask,cooldown,recipe,frames,mode)
        return self.receive_fast_step(ticket)

    def submit_fast_step(self,action,mask,cooldown,recipe,frames=2,mode=3):
        self.prepare_step(mask,frames)
        self._parameters(action,cooldown,recipe,mode)
        return self.channel.submit(mask=mask,frames=frames,operation=3)

    def receive_fast_step(self,ticket):
        state,reply=self.channel.receive(ticket)
        state,info=self.finish_step(state,reply)
        vector=self._observation()
        return state,vector,int(self.channel.words[57]),info,self.status()

    def status(self):
        if self.channel is None:raise RuntimeError("native status requires the active shared channel")
        keys=("stage","supervisor","setup","transition","cleared","retry_menu","practice","retries","route","clock","next","globals")
        result={key:int(value) for key,value in zip(keys,self.channel.words[600:612])}
        if result["next"]>=2**31:result["next"]-=2**32
        result.update(simstatus=1,frame=self.frames)
        return result
