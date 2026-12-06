"""Write a reviewable native policy/configuration identity without evaluation."""

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1010_native_acceptance import required_sources
from touhou_rl.training_arena.logic import sha256


def main(args):
    if args.out.exists():raise FileExistsError(args.out)
    config={'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha256(args.checkpoint),'binary':str(args.binary),'binary_sha256':sha256(args.binary),
            'draw_reference_sha256':sha256(args.reference),'backend':args.backend,'cap':180000,
            'recipe':{'horizon':16,'margin':4.,'aim':.04,'target_y':368.,'bomb_margin':-2.},
            'source_sha256':{path:sha256(ROOT/path) for path in required_sources(args.backend)},
            'game_assets':{name:sha256(args.game/name) for name in ('th08.dat','thbgm.dat','score.dat','modern-files.txt') if (args.game/name).is_file()},
            'purpose':args.purpose,'qualification':'actual full 32-root development action/reward audit and >=30/32 required before final allocation',
            'acceptance':'same frozen policy and native backend, >=61/64 total, each panel >=30/32, natural Normal no continues; full independent action and ending audit'}
    save_json(args.out,config);print('native configuration frozen',args.out,config['checkpoint_sha256'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','binary','reference','game','out'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--backend',choices=('native394-v1','native522-phase-v1'),required=True)
    parser.add_argument('--purpose',required=True);main(parser.parse_args())
