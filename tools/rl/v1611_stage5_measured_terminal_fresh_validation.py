"""Run one fresh paired validation of the frozen terminal re-ranker."""

import argparse
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1587_stage5_return_refit_fresh_validation import OUT as PREVIOUS, main

OUT = Path('.tmp_v1611_stage5_measured_terminal_fresh_validation_20261202')
SEEDS = range(37600, 37632)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--screen', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not OUT.exists()
    try:
        main(args.fit, args.screen, out=OUT, seeds=SEEDS, prior_reservations=(PREVIOUS/'plan.json',), launcher=__file__)
    except Exception as error:
        if OUT.is_dir():
            save_json(OUT/'execution_failure.json', {'error':repr(error)})
        raise
