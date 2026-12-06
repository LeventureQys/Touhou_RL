"""Preserve native522 while appending a read-only32-frame geometry forecast."""
from dataclasses import replace

import numpy as np

from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


class DualHorizonEnv(PhaseLogicEnv):
    observation_size=576
    reference_observation_size=522
    encoder_label='native522-v1+horizon32-risk54-v1'

    def _augment(self,state,short,previous,cooldown,recipe,reply):
        if recipe.horizon!=16:raise ValueError('dual schema requires the frozen16-frame reference recipe')
        other,long,long_reply=PhaseLogicEnv.observe(self,previous,cooldown,replace(recipe,horizon=32),3)
        assert state==other and reply['hash']==long_reply['hash'] and int(long_reply['advanced'])==0
        assert np.array_equal(short[:339],long[:339]) and np.array_equal(short[393:],long[393:])
        return np.r_[short,long[339:393]].astype(np.float32)

    def observe(self,previous,cooldown,recipe,mode=3):
        if mode!=3:raise ValueError('dual schema requires motion-compensated native mode3')
        state,short,reply=PhaseLogicEnv.observe(self,previous,cooldown,recipe,mode)
        return state,self._augment(state,short,previous,cooldown,recipe,reply),reply

    def submit_fast_step(self,action,mask,cooldown,recipe,frames=2,mode=3):
        if mode!=3 or recipe.horizon!=16:raise ValueError('dual schema requires the original16-frame recipe and native mode3')
        self._dual_action=action;self._dual_recipe=recipe
        return PhaseLogicEnv.submit_fast_step(self,action,mask,cooldown,recipe,frames,mode)

    def receive_fast_step(self,ticket):
        state,short,cooldown,info,native=PhaseLogicEnv.receive_fast_step(self,ticket)
        if info['terminated']:
            # An absorbing terminal suffix is never supplied as an actor input.
            vector=np.r_[short,np.zeros(54,dtype=np.float32)]
        else:
            vector=self._augment(state,short,self._dual_action,cooldown,self._dual_recipe,info['reply'])
        return state,vector,cooldown,info,native
