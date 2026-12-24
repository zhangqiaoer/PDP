# self supervised multimodal multi-task learning network# 自监督多模态多任务学习网络
import os
import sys
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence# 用于RNN序列处理的工具函数

from models.subNets.BertTextEncoder import BertTextEncoder
from models.subNets.transformers_encoder.transformer import TransformerEncoder 

__all__ = ['MMModel']


class MMModel(nn.Module):
    def __init__(self, args):
        super(MMModel, self).__init__()
        self.tlen, self.alen, self.vlen = args.seq_lens #mosi:(50,375,500) mosei:(50, 500, 375)
        #1- text audio vision subnets
        self.aligned = args.need_data_aligned
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)
        text_in, audio_in, video_in = args.feature_dims #768--30,5-->16, 20-->32
        # 定义文本、音频、视频的子网络（AuViSubNet含LSTM层）
        self.text_model2 = AuViSubNet(text_in, args.t_lstm_hidden_size, 30, \
                            num_layers=args.t_lstm_layers, dropout=args.t_lstm_dropout)
        self.audio_model = AuViSubNet(audio_in, args.a_lstm_hidden_size,30, \
                            num_layers=args.a_lstm_layers, dropout=args.a_lstm_dropout)
        self.video_model = AuViSubNet(video_in, args.v_lstm_hidden_size, 30, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)

        #2- text-audio-vision  transformers  # 2- 文本-音频-视频的Transformer相关参数
        self.num_heads = args.num_heads
        self.layers = args.layers
        self.attn_dropout = args.attn_dropout
        self.relu_dropout = args.relu_dropout
        self.res_dropout = args.res_dropout
        self.embed_dropout = args.embed_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.attn_mask = args.attn_mask
        self.text_dim, self.audio_dim, self.video_dim = args.feature_dims #768,5-->16, 20-->32 # 各模态原始特征维度
         # 定义各模态的Transformer编码器（用于自注意力）
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3)

        # 3-fusion
        # the post_fusion layers# 融合后的dropout层
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)#(768+32+16 --> 128) (30+30+30-->128)
        # 融合后的全连接层（输入维度180=30*6，输出为配置的融合维度）
        self.post_fusion_layer_1 = nn.Linear(180, args.post_fusion_dim)
        # self.post_fusion_layer_1 = nn.Linear(90, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)# 最终输出层（单任务预测）

        # the classify layer for text# 文本模态的分类层
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(30 + 30, args.post_text_dim) # (768 --> 64) (30-->64)
        #self.post_text_layer_1 = nn.Linear(30, args.post_text_dim) 
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim) # 64 --> 64
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio# 音频模态的分类层
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(30 + 30, args.post_audio_dim)# 16 --> 16 (60-->16)
        #self.post_audio_layer_1 = nn.Linear(30, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 16-->16
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video# 视频模态的分类层
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(30 + 30, args.post_video_dim) # 32 --> 32 (60-->32)
        #self.post_video_layer_1 = nn.Linear(30, args.post_video_dim)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)# 32 --> 32
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)
    
    def get_network(self, self_type="l", layers=-1): # 根据模态类型定义Transformer编码器的参数
        if self_type in ["l", "al", "vl"]:
            embed_dim, attn_dropout = 30, self.attn_dropout
        elif self_type in ["a", "la", "va"]:
            embed_dim, attn_dropout = 30, self.attn_dropout_a
        elif self_type in ["v", "lv", "av"]:
            embed_dim, attn_dropout = 30, self.attn_dropout_v
        elif self_type == "l_mem":
            embed_dim, attn_dropout = 30, self.attn_dropout
        elif self_type == "a_mem":
            embed_dim, attn_dropout = 30, self.attn_dropout
        elif self_type == "v_mem":
            embed_dim, attn_dropout = 30, self.attn_dropout
        else:
            raise ValueError("Unknown network type")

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
     
    def forward(self, text, audio, video): #text_raw (32,3,50)
        audio, audio_lengths = audio #(32,375,5)# 解包音频数据和长度(32,375,5)
        video, video_lengths = video #(32,500,20)
        text_bert = self.text_model(text)#[32,50,768]# 文本通过BERT编码得到(32,50,768
        
        # 处理各模态长度（转为CPU上的int64类型）
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        video_lengths = video_lengths.cpu().to(torch.int64)
        # 计算文本长度（通过掩码求和）
        mask_len = torch.sum(text[:,1,:], dim=1, keepdim=True)#(b,1)
        text_lengths = mask_len.squeeze().int().detach().cpu()      

        ###Structure 2 --> LSTM LSTM处理
        if self.aligned:# 如果需要数据对齐，使用文本长度统一处理
            text_early ,v_hidden = self.text_model2(text_bert, text_lengths)
            audio_early, a_hidden = self.audio_model(audio, text_lengths)
            video_early, v_hidden = self.video_model(video, text_lengths)
        else:#不对齐则使用各模态自身长度
            text_early, t_hidden  = self.text_model2(text_bert, text_lengths)#(32,50,768)-->(32,50,30)(32,34,30)|(32,30) 
            audio_early, a_hidden  = self.audio_model(audio, audio_lengths)#(32,375,5) -->(32,375,30)（32,118,30)|(32,30)
            video_early, v_hidden  = self.video_model(video, video_lengths)#(32,500,20) --> (32,500,30)(32,141,30)|(32,30)


        ###Structure 3--TransformerTransformer自注意力
        # (50,B,30) (B,16,30)-->(16,B,30) (l,a,v)(0,1,2)  #(32,768,50)(B,D,L)
        text_early = text_early.permute(1, 0, 2)#(B,L,D)-->(L,B,D)
        audio_early = audio_early.permute(1, 0, 2)#(32,5,375)-->(L,B,D)
        video_early = video_early.permute(1, 0, 2)#(32,20,500)-->(L,B,D)
        # 文本通过Transformer自注意力
        h_l = self.trans_l_mem(text_early)#[50,32,30] |(34,32,30)
        if type(h_l) == tuple:
            h_l = h_l[0]
        last_h_l = last_hl = h_l[-1] #(32,30)# 取最后一个时间步的输出(32,30)
        last_h_l =  torch.cat([last_h_l, t_hidden], dim=-1) #(32,30+30)# 拼接隐藏状态(32, 60)

        #(50,32,768) (16,32,768)
        h_a = self.trans_a_mem(audio_early) #(375,32,30) | (118,32,30)
        if type(h_a) == tuple:
            h_a = h_a[0]
        last_h_a = last_ha = h_a[-1] #(32,30)
        last_h_a =  torch.cat([last_h_a, a_hidden], dim=-1) #(32,30+30)

        h_v = self.trans_v_mem(video_early) #(500,32,30)
        if type(h_v) == tuple:
            h_v = h_v[0]
        last_h_v = last_hv = h_v[-1] #(32,30)
        last_h_v =  torch.cat([last_h_v, v_hidden], dim=-1) #(32,30+30)
        
        #Structure 4 -- fusion融合与预测
        fusion_h = torch.cat([last_h_l, last_h_a, last_h_v], dim=-1) # 融合各模态特征(32, 180)
        fusion_h = self.post_fusion_dropout(fusion_h)
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False)# 第一层全连接
        # text# 音频模态预测
        text_h = self.post_text_dropout(last_h_l)
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False)
        # audio
        audio_h = self.post_audio_dropout(last_h_a)
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False)
        # vision
        video_h = self.post_video_dropout(last_h_v)
        video_h = F.relu(self.post_video_layer_1(video_h), inplace=False)

        # classifier-fusion# 融合模态最终预测
        x_f = F.relu(self.post_fusion_layer_2(fusion_h), inplace=False)
        output_fusion = self.post_fusion_layer_3(x_f)

        # classifier-text# 文本模态最终预测
        x_t = F.relu(self.post_text_layer_2(text_h), inplace=False)
        output_text = self.post_text_layer_3(x_t)

        # classifier-audio# 音频模态最终预测
        x_a = F.relu(self.post_audio_layer_2(audio_h), inplace=False)
        output_audio = self.post_audio_layer_3(x_a)

        # classifier-vision# 视频模态最终预测
        x_v = F.relu(self.post_video_layer_2(video_h), inplace=False)
        output_video = self.post_video_layer_3(x_v)

        res = {
            'M': output_fusion, 
            'T': output_text,# 文本模态输出
            'A': output_audio,
            'V': output_video,
            'Feature_t': text_h,
            'Feature_a': audio_h,# 音频特征
            'Feature_v': video_h,
            'Feature_f': fusion_h,
        }
        return res


class MLPLayer(nn.Module):# MLP层（含1D卷积和激活函数）
    def __init__(self, dim, embed_dim, is_Fusion=False):
        super().__init__()
        if is_Fusion:
            self.conv = nn.Conv1d(dim, embed_dim, kernel_size=1, padding=0)
        else:
            self.conv = nn.Conv1d(dim, embed_dim, kernel_size=1, padding=0)
        self.act = nn.GELU()# GELU激活函数

    def forward(self, x):
        return self.act(self.conv(x)) # 卷积后应用激活

class AuViSubNet(nn.Module):
    def __init__(self, in_size, hidden_size, out_size, num_layers=1, dropout=0.2, bidirectional=False):
        '''
        Args:
            in_size: input dimension
            hidden_size: hidden layer dimension
            num_layers: specify the number of layers of LSTMs.
            dropout: dropout probability
            bidirectional: specify usage of bidirectional LSTM
        Output:
            (return value in forward) a tensor of shape (batch_size, out_size)
                    
        参数:
            in_size: 输入维度
            hidden_size: LSTM隐藏层维度
            num_layers: LSTM层数
            dropout: dropout概率
            bidirectional: 是否使用双向LSTM
        输出:
            前向传播返回的张量形状为(batch_size, out_size)
        '''
        
        super(AuViSubNet, self).__init__()# 定义LSTM层
        self.rnn = nn.LSTM(in_size, hidden_size, num_layers=num_layers, dropout=dropout, bidirectional=bidirectional, batch_first=True)
        self.dropout = nn.Dropout(dropout)# dropout层
        self.linear_1 = nn.Linear(hidden_size, out_size)# 线性层（输出维度out_size）

    def forward(self, x, lengths):
        '''
        x: (batch_size, sequence_len, in_size)
        '''
        packed_sequence = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False) # 对序列进行打包（处理变长序列）
        output, final_states = self.rnn(packed_sequence)#[0]:(1,32,32) [1]:(1,32,32)# LSTM输出和最终状态
        output, _ = pad_packed_sequence(output, batch_first=True)  # (B, L, H)(32,30,128) # 解包序列（恢复填充）
        # 处理最终状态和输出
        h1 = self.dropout(final_states[0].squeeze())# 最终隐藏状态（去除多余维度）
        h2 = self.dropout(output) # 序列输出
        #y_1 = self.linear_1(h1) #(32,30)
        y_1 = self.linear_1(h1[-1]) #two floor(B,D) # 取最后一层的隐藏状态并映射到输出维度
        y_2 = self.linear_1(h2) #(32,80,30)# 序列输出映射到输出维度
        return y_2, y_1# 返回序列特征和最终隐藏状态特征