'''Baseline_MPLMM0 是一个多模态 Transformer 融合模型，
利用 RoBERTa + Data2Vec 提取文本和音频特征，通过六路跨模态注意力实现模态间交互，再经自注意力整合、线性残差层输出情感预测值。'''

import torch
import torch.nn.functional as F
from torch import nn
from models.subNets.transformers_encoder.transformer import TransformerEncoder 
from transformers import RobertaModel, Data2VecAudioModel
from config.paths import pretrained_dir
#RobertaModel → 文本特征提取（BERT 的变体，语义更强）
#Data2VecAudioModel → 音频特征提取（来自 Facebook 的 self-supervised 模型）。

__all__ = ['Baseline_MPLMM0']#声明当前文件对外暴露的类为 Baseline_MPLMM0，便于其他模块通过 from ... import * 导入

'''
MOSI: baseline-MPLMM teacher#教师模型
'''

class Baseline_MPLMM0(nn.Module):
    def __init__(self, hyp_params):
        super(Baseline_MPLMM0, self).__init__()
        self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 加载预训练的 RoBERTa 模型（用于提取文本特征），路径为服务器上的本地存储
        self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio 

        self.orig_d_l, self.orig_d_a, self.orig_d_v =   (1024,768,20) #原始特征维度：文本 1024、音频 768、视觉 20
        self.d_l, self.d_a, self.d_v = (30,30,30) #(30,30,30) #统一映射维度：30 → 通过 Conv1d 压缩各模态维度
           #这些超参数来自外部配置文件
        #    从 hyp_params 中读取注意力头数、层数、各种 dropout 概率等超参数，用于配置 Transformer 编码器。
        #    不同模态（文本 / 音频 / 视觉）的注意力 dropout 可单独设置（如 attn_dropout_a 是音频专用）。
        self.use_bert = hyp_params.use_bert
        self.num_heads = hyp_params.num_heads
        self.layers = hyp_params.layers
        self.attn_dropout = hyp_params.attn_dropout
        self.attn_dropout_a = hyp_params.attn_dropout_a
        self.attn_dropout_v = hyp_params.attn_dropout_v
        self.relu_dropout = hyp_params.relu_dropout
        self.res_dropout = hyp_params.res_dropout
        self.out_dropout = 0.1#false
        self.embed_dropout = hyp_params.embed_dropout
        self.attn_mask = hyp_params.attn_mask
        
       #prompt_length 和 prompt_dim 与提示学习（Prompt Learning）相关
        self.prompt_length = hyp_params.prompt_length
        self.prompt_dim =  60 #30
        self.llen, self.alen, self.vlen = (96,299,500)#llen/a/vlen 是各模态输入序列的固定长度（预处理时已对齐
        combined_dim = self.d_l + self.d_a + self.d_v
        combined_dim = 2 * (self.d_l + self.d_a + self.d_v)#融合维度计算：每个模态经跨模态交互后输出 2 倍原始维度（见后续代码），因此总维度为 2*(30+30+30)=180。
        output_dim = 1 #1#模型输出为单值（如 MOSI/MOSEI 数据集中的情感分数）。
    
# 用 1×1 卷积把原始维度映射到低维空间（30维）。
# 保留时间序列结构（所以用 Conv1d 而不是 Linear）1x1 卷积的作用：仅改变通道数（维度），不改变序列长度，适合特征维度转换
        # 1. Temporal convolutional layers
        self.proj_l = nn.Conv1d(
            self.orig_d_l, self.d_l, kernel_size=1, padding=0, bias=False
        )
        self.proj_a = nn.Conv1d(
            self.orig_d_a, self.d_a, kernel_size=1, padding=0, bias=False
        )
        self.proj_v = nn.Conv1d(
            self.orig_d_v, self.d_v, kernel_size=1, padding=0, bias=False
        )
#定义 6 个跨模态 Transformer 编码器，分别处理不同模态对的交互（如 la 表示 “文本（l）结合音频（a）”
        # 2. Crossmodal Attentions
        self.trans_l_with_a = self.get_network(self_type="la")
        self.trans_l_with_v = self.get_network(self_type="lv")

        self.trans_a_with_l = self.get_network(self_type="al")
        self.trans_a_with_v = self.get_network(self_type="av")

        self.trans_v_with_l = self.get_network(self_type="vl")
        self.trans_v_with_a = self.get_network(self_type="va")

#每个模态在跨模态交互后，通过自注意力网络进一步提炼特征（称为 “记忆层”），固定为 3 层，用于捕捉时序依赖和模态内部特征整合。
        # 3. Self Attentions (Could be replaced by LSTMs, GRUs, etc.)
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3)

#最后通过两层线性 + 残差连接输出预测结果（维度为 1，对应回归任务）。
        # Projection layers
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

#根据模态类型动态构造不同的 TransformerEncoder
    def get_network(self, self_type="l", layers=-1):
        #根据类型确定输入维度和注意力dropout
        if self_type in ["l", "al", "vl"]:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ["a", "la", "va"]:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ["v", "lv", "av"]:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        elif self_type == "l_mem":
            embed_dim, attn_dropout = 2 * self.d_l, self.attn_dropout# 文本跨模态后维度翻倍
        elif self_type == "a_mem":
            embed_dim, attn_dropout = 2 * self.d_a, self.attn_dropout# 音频跨模态后维度翻倍
        elif self_type == "v_mem":
            embed_dim, attn_dropout = 2 * self.d_v, self.attn_dropout# 视觉跨模态后维度翻倍
        else:
            raise ValueError("Unknown network type")
        # 返回配置好的Transformer编码器
        return TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=self.num_heads,
            layers=max(self.layers, layers),
            attn_dropout=attn_dropout,
            relu_dropout=self.relu_dropout,
            res_dropout=self.res_dropout,
            embed_dropout=self.embed_dropout,
            attn_mask=self.attn_mask,
        )
    
#text_inputs, text_mask → 文本序列与掩码；audio_inputs, audio_mask → 音频输入；
# vision_feature, vision_mask → 视觉特征；missing_mod → 用于缺失模态实验。
    def forward(self,text_inputs, text_mask, audio_inputs, audio_mask, 
                 vision_feature,vision_mask, missing_mod=None):#(32,50,768) (32,50,74) (32,50,35)
        #Text# 文本特征：RoBERTa输出 [batch_size, 96, 1024]
        raw_output = self.text_model(text_inputs, text_mask, return_dict=True)        
        T_last_hidden_state = raw_output["last_hidden_state"] # [b,96,1024]
        x_l =  T_last_hidden_state

        #Audio # 音频特征：Data2Vec输出 [batch_size, 299, 768]
        audio_out = self.data2vec_model(audio_inputs, audio_mask, output_attentions=True)
        A_hidden_states = audio_out.last_hidden_state  # [b,299,768]
        x_a = A_hidden_states

        #Vision# 视觉特征：直接使用输入 [batch_size, 500, 20]
        x_v = vision_feature # [b,500,20]

#让维度从 [batch, length, dim] → [length, batch, dim]，以符合 Transformer 的输入格式。
        x_l = F.dropout(
            x_l.transpose(1, 2), p=self.embed_dropout, training=self.training# [batch, 1024, 96] → 转置后加dropout，增强泛化性
        ) #(32,768,50) (b,1024,96)
        x_a = x_a.transpose(1, 2) #(32,74,50) (b,768,299)
        x_v = x_v.transpose(1, 2) #(32,35,50) (b,20,500)
        
        #维度到统一空间
        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l) #(32,30,50)# [batch, 30, 96]（文本投影到30维）
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a) #(32,30,50)# [batch, 30, 299]（音频投影到30维）
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v) #(32,30,50)# [batch, 30, 500]（视觉投影到30维）
#Transformer 通常要求输入格式为 [seq_len, batch_size, dim]，因此通过 permute 调整维度顺序。
        proj_x_a = proj_x_a.permute(2, 0, 1)# [299, batch, 30]（序列长度在前，适配Transformer）
        proj_x_v = proj_x_v.permute(2, 0, 1)#(50,32,30)# [500, batch, 30]
        proj_x_l = proj_x_l.permute(2, 0, 1)# [96, batch, 30]

        h_l_with_as = self.trans_l_with_a(proj_x_l, proj_x_a, proj_x_a)#(50,32,30)# 文本与音频交互 → [96, batch, 30]
        h_l_with_vs = self.trans_l_with_v(proj_x_l, proj_x_v, proj_x_v)#(50,32,30)# 文本与视觉交互 → [96, batch, 30]
        h_ls = torch.cat([h_l_with_as, h_l_with_vs], dim=2)#(50,32,60)# 拼接两种交互结果 → [96, batch, 60]（30+30）
        h_ls = self.trans_l_mem(h_ls)#(50,32,60)# 文本自注意力记忆层 → [96, batch, 60]
        if type(h_ls) == tuple:
            h_ls = h_ls[0]# 若返回元组，取第一个元素（特征）
        last_h_l = last_hs = h_ls[-1] #(32,60)# 取序列最后一个时间步的特征 → [batch, 60]

        h_a_with_ls = self.trans_a_with_l(proj_x_a, proj_x_l, proj_x_l)# 音频与文本交互
        h_a_with_vs = self.trans_a_with_v(proj_x_a, proj_x_v, proj_x_v)# 音频与视觉交互
        h_as = torch.cat([h_a_with_ls, h_a_with_vs], dim=2)# [299, batch, 60]
        h_as = self.trans_a_mem(h_as)#(50,32,60)# 音频自注意力记忆层
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = last_hs = h_as[-1]#(32,60)

        h_v_with_ls = self.trans_v_with_l(proj_x_v, proj_x_l, proj_x_l)
        h_v_with_as = self.trans_v_with_a(proj_x_v, proj_x_a, proj_x_a)
        h_vs = torch.cat([h_v_with_ls, h_v_with_as], dim=2)
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = last_hs = h_vs[-1]#(32,60)

        last_hs = torch.cat([last_h_l, last_h_a, last_h_v], dim=1)#(32,180)# 拼接文本、音频、视觉的最终特征 → [batch, 180]（60+60+60）

        # A residual block# 残差连接块：增强特征表达
        last_hs_proj = self.proj2(
            F.dropout(
                F.relu(self.proj1(last_hs)), p=self.out_dropout, training=self.training
            )
        )#(32,180)
        last_hs_proj += last_hs#(32,180)# 残差相加

        output = self.out_layer(last_hs_proj)#(32,1)#最终输出层 → [batch, 1]
        res = {
            'M': output,
        }
        #return output
        return res