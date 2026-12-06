"""Selective576 for verified4B/5 PS0 and6B mobile zero-bomb residual policies."""
import numpy as np
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv


def risk_active(state):
    if state['bombs_remaining'] != 0:
        return False
    return ((state['stage'] in (4, 5) and state['player_state'] == 0)
            or (state['stage'] == 7 and state['player_state'] in (0, 3)))


class CampaignLogicEnv(DualHorizonEnv):
    encoder_label = 'native522-v1+4B5-ps0-6B-mobile-bomb0-horizon32-risk54-v1'

    def _augment(self, state, short, previous, cooldown, recipe, reply):
        if risk_active(state):
            return super()._augment(state, short, previous, cooldown, recipe, reply)
        # Explicit padding, valid only for policies independently checked to
        # return their522 baseline outside these resource/terminal scopes.
        return np.r_[short, np.zeros(54, dtype=np.float32)].astype(np.float32)
