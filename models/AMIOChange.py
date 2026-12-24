"""
AIO -- All Model in One
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parameter import Parameter
from torch.nn.init import xavier_uniform, xavier_normal, orthogonal

from models.subNets.AlignNets import AlignSubNet
from models.multiTask import *

__all__ = ['AMIOChange']

MODEL_MAP = {
     'self_mm': SELF_MM,
     #'mm_prompt':  MMPromptModel_04_SIMS, # sims 主模型: missing rate
     #'mm_prompt': ModelAV_02, #模态消融SIMS
     #'mm_prompt': MMPromptModel_03_MPLMM, # mosi 
     
     #'mm_prompt': MMPromptModel_03_learner, # now Use mosi mosei 主模型
     #'mm_prompt': ModelAV_03_learner  #模态消融mosi  
     
    #'mm_prompt': Baseline_MPLMM1,# MOSI baseline-MPLMM student
    #'mm_prompt': MMPromptModel_03_learnerNew,# new 模态长度不对齐
    
    'mm_prompt': MMPromptModel_03_learner, # now Use mosi student model
}

class AMIOChange(nn.Module):
    def __init__(self, args):
        super(AMIOChange, self).__init__()
        self.need_model_aligned = args.need_model_aligned#是否需要 “模型级对齐” 的标志（即统一不同模态的序列长度）
        # simulating word-align network (for seq_len_T == seq_len_A == seq_len_V)
        if(self.need_model_aligned):
            self.alignNet = AlignSubNet(args, 'avg_pool')#初始化 AlignSubNet（对齐子网络），采用 'avg_pool'（平均池化）方式统一文本、音频、视频的序列长度（例如将不同长度的模态特征池化为相同长度）。
            if 'seq_lens' in args.keys():#若配置参数 args 中包含 seq_lens（序列长度）
                args.seq_lens = self.alignNet.get_seq_len()#则更新为对齐网络输出的序列长度（确保后续模块使用对齐后的长度）。
       # MMModel = MODEL_MAP[args.mmModelName]
        promptModel = MODEL_MAP[args.promptModelName]
        #lastModel = MODEL_MAP[args.modelName]
        #self.Model = lastModel(args)
        #self.ModelBase = MMModel(args)
        self.Model = promptModel(args)

    # def forward(self, text_x, audio_x, video_x, missing_mode):
    #     if(self.need_model_aligned):
    #         text_x, audio_x, video_x = self.alignNet(text_x, audio_x, video_x)
    #     # modelBase = self.ModelBase(text_x, audio_x, video_x)
    #     model = self.Model(text_x, audio_x, video_x,  missing_mode)
    #     return model

    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode):
        if(self.need_model_aligned):
           text_inputs, text_mask, audio_inputs, audio_mask,vision_feature, vision_mask = self.alignNet(text_inputs, text_mask, audio_inputs, audio_mask, 
                                                                                                        vision_feature, vision_mask)
        model = self.Model(text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask, missing_mode)
        return model