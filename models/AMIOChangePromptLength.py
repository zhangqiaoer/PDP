"""
AIO wrapper for prompt-length sensitivity experiments.
"""
import torch.nn as nn

from models.subNets.AlignNets import AlignSubNet
from models.multiTask.MMPromptModel_03_learner_PromptLength import MMPromptModel_03_learner_PromptLength

__all__ = ["AMIOChangePromptLength"]


MODEL_MAP = {
    "mm_prompt_length": MMPromptModel_03_learner_PromptLength,
    "mm_prompt": MMPromptModel_03_learner_PromptLength,
}


class AMIOChangePromptLength(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.need_model_aligned = args.need_model_aligned
        if self.need_model_aligned:
            self.alignNet = AlignSubNet(args, "avg_pool")
            if "seq_lens" in args.keys():
                args.seq_lens = self.alignNet.get_seq_len()
        self.Model = MODEL_MAP[args.promptModelName](args)

    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode):
        if self.need_model_aligned:
            text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask = self.alignNet(
                text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask
            )
        return self.Model(text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode)
