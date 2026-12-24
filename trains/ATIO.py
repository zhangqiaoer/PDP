"""
AIO -- All Trains in One
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parameter import Parameter
from torch.nn.init import xavier_uniform, xavier_normal, orthogonal

from trains.multiTask import *

__all__ = ['ATIO']

class ATIO():
    def __init__(self):
        self.TRAIN_MAP = {
           'self_mm': SELF_MM,
           
           #'mm_prompt': MMPromptModel_1,#去掉自监督+单独训练prompt模型
           #'mm_prompt': MMPromptModel_01,#单独训练prompt模型
           
           'mm_prompt': MMPromptModel, #联合训练T S

           'mm_base' : MMModel,#mosi mosei Base model Train
        }
    
    # def getTrain(self, args):
    #     # self.TRAIN_MAP[args.modelName.lower()](args)
    #     # self.TRAIN_MAP[args.promptModelName.lower()](args)
    #     # self.TRAIN_MAP[args.mmBaseModelName.lower()](args)
    #     return self.TRAIN_MAP[args.mmBaseModelName.lower()](args)

    def getTrain(self, args):
        if hasattr(args, 'teacherModel_save_path'):
            return self.TRAIN_MAP[args.promptModelName.lower()](args)
        return self.TRAIN_MAP[args.mmBaseModelName.lower()](args)



    