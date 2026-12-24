import torch

from models.multiTask.MMModel_03_MPLMM import MMModel_03_MPLMM


__all__ = ["MMModel_03_MPLMM_MS"]


class MMModel_03_MPLMM_MS(MMModel_03_MPLMM):
    """MS baseline: teacher backbone with default values for missing modalities."""

    def _apply_missing_defaults(
        self,
        text_inputs,
        text_mask,
        audio_inputs,
        audio_mask,
        vision_feature,
        vision_mask,
        missing_mode,
    ):
        text_inputs = text_inputs.clone()
        text_mask = text_mask.clone()
        audio_inputs = audio_inputs.clone()
        audio_mask = audio_mask.clone()
        vision_feature = vision_feature.clone()
        vision_mask = vision_mask.clone()

        device = text_inputs.device
        missing_mode = torch.as_tensor(missing_mode, device=device)

        def fill_text(mask):
            if mask.any():
                text_inputs[mask] = 1
                text_mask[mask] = 0

        def fill_audio(mask):
            if mask.any():
                audio_inputs[mask] = 0
                audio_mask[mask] = 0

        def fill_vision(mask):
            if mask.any():
                vision_feature[mask] = 0
                vision_mask[mask] = 0

        fill_text((missing_mode == 0) | (missing_mode == 3) | (missing_mode == 4))
        fill_audio((missing_mode == 1) | (missing_mode == 3) | (missing_mode == 5))
        fill_vision((missing_mode == 2) | (missing_mode == 4) | (missing_mode == 5))

        return text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask

    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode=None):
        if self.return_recovery_features and missing_mode is not None:
            full_outputs = super().forward(text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask)
            text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask = self._apply_missing_defaults(
                text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode
            )
            outputs = super().forward(text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask)
            rec_t, rec_a, rec_v = outputs["rec_t"], outputs["rec_a"], outputs["rec_v"]
            outputs["gt_t"] = full_outputs["gt_t"]
            outputs["gt_a"] = full_outputs["gt_a"]
            outputs["gt_v"] = full_outputs["gt_v"]
            outputs["rec_t"] = rec_t
            outputs["rec_a"] = rec_a
            outputs["rec_v"] = rec_v
            return outputs
        if missing_mode is not None:
            text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask = self._apply_missing_defaults(
                text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode
            )
        return super().forward(text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask)
