"""v3.8.0: real-interaction pixel-temporal learning.

The package starts from contracts and rollout bookkeeping only.  Nothing here
claims a capability: the perceptual model, the learner and the live environment
are added by later work packages, each behind its own tests and evidence.

See ``Document/Update/Alpha/v3.8.0/推进方案.md`` for the route and
``Document/Update/Alpha/v3.8.0/证据重置.md`` for the corrected history this
package must not repeat.
"""

from .contracts import (
    DEFAULT_PERIOD_FRAMES,
    LOGICAL_FPS,
    MASK_LATENCY_FRAMES,
    MOVE_LATENCY_FRAMES,
    ActuationModel,
    ActionRequest,
    ContractError,
    EnvStepResult,
    PolicyStep,
    SequenceSpan,
    Termination,
    discount_for,
    gae,
    group_by_episode,
    hidden_reset_mask,
    normalise,
    plan_sequences,
)
from .rollout import (
    EpisodeWindow,
    RolloutRecorder,
    build_windows,
    iter_batches,
)
from .driver import (
    Actor,
    Environment,
    EpisodeSummary,
    ProtocolAbort,
    bootstrap_map,
    run_episode,
    run_episodes,
    summarise,
)
from .live import ActorObservation, LiveAdapter, LiveObservation, classify_termination
from .context import CONTEXT_DIM, ActionContext, context_tensor_rows
from .critic import (
    PRIVILEGED_DIM,
    CriticConfig,
    PrivilegedCritic,
    explained_variance,
    privileged_features,
)
from .task import (
    EventSpec,
    EventTask,
    RewardSpec,
    TaskError,
    survival_return,
)
from .pixels import (
    PLAYFIELD_HEIGHT,
    PLAYFIELD_WIDTH,
    PixelError,
    PlayfieldView,
    TensorObservationEnv,
    crop_playfield,
    observation_to_tensor,
)

__all__ = [
    "CONTEXT_DIM",
    "PRIVILEGED_DIM",
    "DEFAULT_PERIOD_FRAMES",
    "LOGICAL_FPS",
    "MASK_LATENCY_FRAMES",
    "MOVE_LATENCY_FRAMES",
    "ActionContext",
    "ActorObservation",
    "CriticConfig",
    "PrivilegedCritic",
    "explained_variance",
    "privileged_features",
    "ActuationModel",
    "ActionRequest",
    "Actor",
    "ContractError",
    "EnvStepResult",
    "Environment",
    "EpisodeSummary",
    "EpisodeWindow",
    "EventSpec",
    "EventTask",
    "LiveAdapter",
    "LiveObservation",
    "PLAYFIELD_HEIGHT",
    "PLAYFIELD_WIDTH",
    "PixelError",
    "PlayfieldView",
    "PolicyStep",
    "ProtocolAbort",
    "RolloutRecorder",
    "RewardSpec",
    "SequenceSpan",
    "TaskError",
    "TensorObservationEnv",
    "Termination",
    "bootstrap_map",
    "build_windows",
    "classify_termination",
    "context_tensor_rows",
    "crop_playfield",
    "discount_for",
    "gae",
    "group_by_episode",
    "hidden_reset_mask",
    "iter_batches",
    "normalise",
    "observation_to_tensor",
    "plan_sequences",
    "run_episode",
    "run_episodes",
    "summarise",
    "survival_return",
]
