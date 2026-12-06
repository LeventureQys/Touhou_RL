"""Reserve previously unexposed acceptance panels before evaluating a policy."""

import json
from pathlib import Path


FRESH_FOLLOWUP_SCREEN = tuple(range(39700, 39712))
EXPANDED_FOLLOWUP_SCREEN = tuple(range(39840, 39856))
FOLLOWUP_TRANSFER_SCREEN = tuple(range(39940, 39956))
FOLLOWUP_SCREENS = (FRESH_FOLLOWUP_SCREEN, EXPANDED_FOLLOWUP_SCREEN, FOLLOWUP_TRANSFER_SCREEN)
FOLLOWUP_SCREEN_SEEDS = frozenset(seed for seeds in FOLLOWUP_SCREENS for seed in seeds)
NATURAL_LATE_TRAINING = tuple(range(38600, 38616))
WIDE_FOLLOWUP_TRAINING = tuple(range(40080, 40112))
REPLICATION_FOLLOWUP_TRAINING = tuple(range(40200, 40232))


EXPOSED_NON_FINAL_SEEDS = frozenset(
    seed
    for cohort in (
        range(38200, 38208),  # Resource gate selection.
        range(38300, 38308),  # Continuation-aware resource gate selection.
        range(38400, 38408),  # 6B teacher student selection.
        range(38500, 38508),  # 6B terminal veto selection.
        NATURAL_LATE_TRAINING,  # Natural 6B gradient-training cohort.
        range(38700, 38708),  # 6B horizon auxiliary selection.
        range(38800, 38808),  # Expanded 6B teacher selection.
        range(38900, 38916),  # Additional natural 6B training cohort.
        range(39000, 39008),  # Fixed-action 6B policy selection.
        range(39100, 39108),  # Measured fixed-action outcome selection.
        range(39200, 39208),  # Stage-five handoff policy selection.
        range(39300, 39312),  # Stage-five matched terminal selection.
        range(39400, 39412),  # Stage-five player state 3 selection.
        range(39500, 39512),  # Stage-five progress and history selection.
        range(39600, 39616),  # Additional stage-five gradient-training cohort.
        *FOLLOWUP_SCREENS,  # Independent stage-five follow-up screens.
        WIDE_FOLLOWUP_TRAINING,
        REPLICATION_FOLLOWUP_TRAINING,
    )
    for seed in cohort
)


def reserve_panel(directory,checkpoint,checkpoint_sha256,binary_sha256):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    trial=0
    while True:
        base=38000+trial*256
        seeds=list(range(base,base+32))+list(range(base+100,base+132))
        if seeds[-1]>65535:raise RuntimeError("acceptance seed registry exhausted")
        if not EXPOSED_NON_FINAL_SEEDS.isdisjoint(seeds):
            trial += 1
            continue
        claim={"trial":trial,"checkpoint":str(checkpoint),"checkpoint_sha256":checkpoint_sha256,
               "binary_sha256":binary_sha256,"seeds":seeds,
               "rule":"all allocated seeds remain exposed even if the evaluation crashes or fails"}
        path=directory/f"panel-{trial:03d}.json"
        try:
            with path.open("x") as stream:stream.write(json.dumps(claim,indent=2)+"\n")
        except FileExistsError:
            trial+=1;continue
        return claim
