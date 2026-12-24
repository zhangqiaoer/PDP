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

__all__ = ['AMIOBase']

MODEL_MAP = {
    'mm_base': MMModel_03_MPLMM, # now use,mosi teacher model
    #'mm_base': MMModel_03_MPLMMNew, # new,模态长度不对齐，去掉
    #'mm_base': MMModel_04_SIMS,# sims专用
    #'mm_base': ModelAV_02, #V A模态   这个应该是笔误吧
    #'mm_base': MMModel_03_VA    #加上Video_model得到mosi-aV.pth
    #'mm_base': Baseline_MPLMM0, # MOSI baseline-MPLMM Teacher 
    #'mm_base': MMModel_03_MPLMMNew, # new,模态长度不对齐
}

class AMIOBase(nn.Module):
    def __init__(self, args):
        super(AMIOBase, self).__init__()
        self.need_model_aligned = args.need_model_aligned
        # simulating word-align network (for seq_len_T == seq_len_A == seq_len_V)
        if(self.need_model_aligned):
            self.alignNet = AlignSubNet(args, 'avg_pool')
            if 'seq_lens' in args.keys():
                args.seq_lens = self.alignNet.get_seq_len()
        MMModel = MODEL_MAP[args.mmBaseModelName]
        self.Model = MMModel(args)#初始化主模型 self.Model，传入配置参数 args。
      

    # def forward(self, text_x, audio_x, video_x):
    #     if(self.need_model_aligned):
    #         text_x, audio_x, video_x = self.alignNet(text_x, audio_x, video_x)
    #     modelBase = self.Model(text_x, audio_x, video_x)
    #     return modelBase
    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask):
        if(self.need_model_aligned):
           text_inputs, text_mask, audio_inputs, audio_mask,vision_feature, vision_mask = self.alignNet(text_inputs, text_mask, audio_inputs, audio_mask, 
                                                                                                        vision_feature, vision_mask)
        modelBase = self.Model(text_inputs, text_mask, audio_inputs, audio_mask, vision_feature, vision_mask)
        return modelBase