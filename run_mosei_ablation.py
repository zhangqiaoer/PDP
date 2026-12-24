import argparse
import sys

import run_ts2 as base
from models.AMIOChangeAblation import AMIOChangeAblation
from trains.ATIO import ATIO
from trains.multiTask.MMPromptModelAblation import MMPromptModelAblation


base.AMIOChange = AMIOChangeAblation

_atio_init = ATIO.__init__


def _atio_init_with_ablation(self):
    _atio_init(self)
    self.TRAIN_MAP["mm_ablation"] = MMPromptModelAblation


ATIO.__init__ = _atio_init_with_ablation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ablation_type", choices=["no_scd", "no_ncd", "no_mcim"], required=True)
    known_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    args = base.parse_args()
    args.ablation_type = known_args.ablation_type
    args.promptModelName = "mm_ablation"
    args.datasetName = "mosei"
    base.logger = base.set_log(args)
    args.seeds = [1111]
    if args.is_tune:
        base.run_tune(args, tune_times=50)
    else:
        base.run_normal(args)
