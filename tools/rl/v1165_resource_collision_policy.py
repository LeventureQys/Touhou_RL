"""Learned current-state safety selection in4B/5; unchanged reference in6B."""
from tools.rl.v1149_dual_collision_policy import DualCollisionForecastPolicy,phase_ids


class ResourceCollisionPolicy(DualCollisionForecastPolicy):
    def __init__(self,checkpoint,identity,phases,trigger=.8,safe=.3):
        super().__init__(checkpoint,identity,phases,trigger,safe)
        self.residual_stage=3

    def active(self,features):
        # Macro labels are currently sampled from the normal movable state.
        # Keep the frozen reference during invulnerability and all other stages.
        return ((features[...,164]>.5)|(features[...,165]>.5))&(features[...,8]>.5)&self.known_phase(features)

    def known_phase(self,features):
        return (phase_ids(features).unsqueeze(-1)==self.allowed_phases).any(-1)
