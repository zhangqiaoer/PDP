import argparse
import sys

import run_ts2 as base
from models.AMIOChangePromptLength import AMIOChangePromptLength
from trains.ATIO import ATIO
from trains.multiTask.MMPromptModel import MMPromptModel


base.AMIOChange = AMIOChangePromptLength

_atio_init = ATIO.__init__


def _atio_init_with_prompt_length(self):
    _atio_init(self)
    self.TRAIN_MAP["mm_prompt_length"] = MMPromptModel


ATIO.__init__ = _atio_init_with_prompt_length


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--prompt_length_override", type=int, required=True)
    known_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    _config_regression = base.ConfigRegression

    class ConfigRegressionPromptLength(_config_regression):
        def get_config(self):
            args = super().get_config()
            args.prompt_length = known_args.prompt_length_override
            return args

    base.ConfigRegression = ConfigRegressionPromptLength

    args = base.parse_args()
    args.datasetName = "mosei"
    args.promptModelName = "mm_prompt_length"
    args.prompt_length = known_args.prompt_length_override
    base.logger = base.set_log(args)
    args.seeds = [1111]
    if args.is_tune:
        base.run_tune(args, tune_times=50)
    else:
        base.run_normal(args)
