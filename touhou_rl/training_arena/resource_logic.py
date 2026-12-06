"""576 inputs with the auxiliary forecast evaluated only where the resource head can act."""
import numpy as np
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv


class ResourceLogicEnv(DualHorizonEnv):
    encoder_label='native522-v1+4B5-ps0-horizon32-risk54-v1'

    def _augment(self,state,short,previous,cooldown,recipe,reply):
        if state['stage'] in (4,5) and state['player_state']==0:
            return super()._augment(state,short,previous,cooldown,recipe,reply)
        # These fields are explicitly inactive padding. The resource policy
        # returns its original522-input frozen reference in every such state.
        return np.r_[short,np.zeros(54,dtype=np.float32)].astype(np.float32)
