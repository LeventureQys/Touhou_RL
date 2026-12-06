"""Keep the actual action body; normalize the intervention classifier before SiLU."""
from torch import nn
from tools.rl.v1195_terminal_clock_policy import TerminalClockPolicy


class NormalizedTerminalPolicy(TerminalClockPolicy):
    def __init__(self,checkpoint,identity,threshold=.5):
        super().__init__(checkpoint,identity,threshold)
        self.gate.adaptive=nn.Sequential(nn.Linear(200,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1))
