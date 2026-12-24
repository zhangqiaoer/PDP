import torch

from models.multiTask.MMPromptModel_03_learner import MMPromptModel_03_learner


__all__ = ["MMPromptModel_03_learner_DP"]


class MMPromptModel_03_learner_DP(MMPromptModel_03_learner):
    """DP baseline: PDP without trainable modality-aware prompts.

    The original PMGM transformation layers keep the same input dimensionality as
    PDP. The prompt slots are fixed all-zero placeholders, so the model cannot
    learn modality-aware prompt vectors.
    """

    def __init__(self, args):
        super().__init__(args)
        self.prompt_learner_T.requires_grad = False
        self.prompt_learner_A.requires_grad = False
        self.prompt_learner_V.requires_grad = False
        with torch.no_grad():
            self.prompt_learner_T.zero_()
            self.prompt_learner_A.zero_()
            self.prompt_learner_V.zero_()
