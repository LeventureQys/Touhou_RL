"""Optional current interpreter timing observations on frozen native394 logic."""

import numpy as np

from touhou_rl.training_arena.fast_logic import FastLogicEnv


class PhaseLogicEnv(FastLogicEnv):
    """522 inputs: unchanged native394 V1 followed by current timing state."""

    observation_size=522
    encoder_label='native394-v1 plus phase128-v1'

    def _observation(self):
        if self.channel.words[58]!=1 or self.channel.words[59]!=522:
            raise RuntimeError('native phase feature encoder unavailable or failed')
        values=self.channel.words[64:586].view('<f4').copy()
        if not np.isfinite(values).all():raise RuntimeError('phase encoder returned nonfinite values')
        return values

    def observe(self,previous,cooldown,recipe,mode=3):
        self.prepare_step(0,1);self._parameters(previous,cooldown,recipe,mode)
        state,reply=self.channel.transact(mask=0,frames=0,operation=6)
        if int(reply['advanced'])!=0:raise RuntimeError('phase observation advanced native logic')
        return state,self._observation(),reply

    def submit_fast_step(self,action,mask,cooldown,recipe,frames=2,mode=3):
        self.prepare_step(mask,frames);self._parameters(action,cooldown,recipe,mode)
        return self.channel.submit(mask=mask,frames=frames,operation=5)
