"""
AIO wrapper for PDP ablation experiments.
"""
import torch.nn as nn

from models.subNets.AlignNets import AlignSubNet
from models.multiTask.MMPromptModel_03_learner import MMPromptModel_03_learner
from models.multiTask.MMPromptModel_03_learner_NoMCIM import MMPromptModel_03_learner_NoMCIM

__all__ = ["AMIOChangeAblation"]


MODEL_MAP = {
    "mm_ablation": MMPromptModel_03_learner,
    "mm_ablation_no_mcim": MMPromptModel_03_learner_NoMCIM,
    "mm_prompt": MMPromptModel_03_learner,
}


class AMIOChangeAblation(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.need_model_aligned = args.need_model_aligned
        if self.need_model_aligned:
            self.alignNet = AlignSubNet(args, "avg_pool")
            if "seq_lens" in args.keys():
                args.seq_lens = self.alignNet.get_seq_len()
        model_name = "mm_ablation_no_mcim" if getattr(args, "ablation_type", "") == "no_mcim" else args.promptModelName
        self.Model = MODEL_MAP[model_name](args)

    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode):
        if self.need_model_aligned:
            text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask = self.alignNet(
                text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask
            )
        return self.Model(text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode)
