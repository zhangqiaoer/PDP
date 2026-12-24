import run_ts2 as base
from models.AMIOChangeDP import AMIOChangeDP
from trains.ATIO import ATIO
from trains.multiTask.MMPromptModel import MMPromptModel


base.AMIOChange = AMIOChangeDP

_atio_init = ATIO.__init__


def _atio_init_with_dp(self):
    _atio_init(self)
    self.TRAIN_MAP["mm_dp"] = MMPromptModel


ATIO.__init__ = _atio_init_with_dp


if __name__ == "__main__":
    args = base.parse_args()
    args.promptModelName = "mm_dp"
    args.datasetName = "mosei"
    base.logger = base.set_log(args)
    args.seeds = [1111]
    if args.is_tune:
        base.run_tune(args, tune_times=50)
    else:
        base.run_normal(args)
