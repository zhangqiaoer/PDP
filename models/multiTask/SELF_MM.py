# self supervised multimodal multi-task learning network
#只用了缺失模态生成（生成提示+缺失信号提示）无需训练教师模型，单模型端到端训练
import os
import sys
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from models.subNets.BertTextEncoder import BertTextEncoder
from models.subNets.transformers_encoder.transformer import TransformerEncoder 

__all__ = ['SELF_MM']

#基础多模态情感感知（无缺失处理）
#完整模态数据场景（基线模型）
#Bert 文本编码器、LSTM 音视频编码器、多模态融合预测头
class SELF_MM(nn.Module):
    def __init__(self, args):
        super(SELF_MM, self).__init__()
        self.l_d,self.a_d,self.v_d = args.feature_dims #768, 5 , 20
        # text subnets
        self.aligned = args.need_data_aligned
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)

        # audio-vision subnets
        audio_in, video_in = args.feature_dims[1:] #5-->16, 20-->32
        self.audio_model = AuViSubNet(audio_in, args.a_lstm_hidden_size, args.audio_out, \
                            num_layers=args.a_lstm_layers, dropout=args.a_lstm_dropout)
        self.video_model = AuViSubNet(video_in, args.v_lstm_hidden_size, args.video_out, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)

        # the post_fusion layers
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)
        self.post_fusion_layer_1 = nn.Linear(args.text_out + args.video_out + args.audio_out, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)
    
        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(args.text_out, args.post_text_dim)
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim)
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(args.audio_out, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim)
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(args.video_out, args.post_video_dim)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)

    def forward(self, text, audio, video, missing_mode = None):
        audio, audio_lengths = audio
        video, video_lengths = video
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        video_lengths = video_lengths.cpu().to(torch.int64)

        mask_len = torch.sum(text[:,1,:], dim=1, keepdim=True)
        text_lengths = mask_len.squeeze().int().detach().cpu()
        text_bert = self.text_model(text) # [32,50,768]
        text = text_bert[:,0,:] #[32,768]

        if self.aligned:
            audio = self.audio_model(audio, text_lengths)
            video = self.video_model(video, text_lengths)
        else:
            audio = self.audio_model(audio, audio_lengths)#(32,375,5) -->(32,16)
            video = self.video_model(video, video_lengths)#(32,500,20) --> (32,32)
        
        # fusion
        fusion_h = torch.cat([text, audio, video], dim=-1)
        fusion_h = self.post_fusion_dropout(fusion_h)
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False)
        # # text
        text_h = self.post_text_dropout(text)
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False)
        # audio
        audio_h = self.post_audio_dropout(audio)
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False)
        # vision
        video_h = self.post_video_dropout(video)
        video_h = F.relu(self.post_video_layer_1(video_h), inplace=False)

        # classifier-fusion
        x_f = F.relu(self.post_fusion_layer_2(fusion_h), inplace=False)
        output_fusion = self.post_fusion_layer_3(x_f)

        # classifier-text
        x_t = F.relu(self.post_text_layer_2(text_h), inplace=False)
        output_text = self.post_text_layer_3(x_t)

        # classifier-audio
        x_a = F.relu(self.post_audio_layer_2(audio_h), inplace=False)
        output_audio = self.post_audio_layer_3(x_a)

        # classifier-vision
        x_v = F.relu(self.post_video_layer_2(video_h), inplace=False)
        output_video = self.post_video_layer_3(x_v)

        res = {
            'M': output_fusion, 
            'T': output_text,
            'A': output_audio,
            'V': output_video,
            'Feature_t': text_h,
            'Feature_a': audio_h,
            'Feature_v': video_h,
            'Feature_f': fusion_h,
        }
        return res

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
        '''
        super(AuViSubNet, self).__init__()
        self.rnn = nn.LSTM(in_size, hidden_size, num_layers=num_layers, dropout=dropout, bidirectional=bidirectional, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.linear_1 = nn.Linear(hidden_size, out_size)

    def forward(self, x, lengths):
        '''
        x: (batch_size, sequence_len, in_size)
        '''
        packed_sequence = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, final_states = self.rnn(packed_sequence)#[0]:(1,32,32) [1]:(1,32,32)
        h = self.dropout(final_states[0].squeeze())
        y_1 = self.linear_1(h)
        return y_1

#提示增强的缺失模态生成 + 情感感知
#模态缺失场景（核心实验模型）
class MMPromptModel(nn.Module):
    def __init__(self, args):
        super(MMPromptModel, self).__init__()
        # text subnets
        self.aligned = args.need_data_aligned
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)

        # audio-vision subnets
        self.text_dim, self.audio_dim, self.video_dim = args.feature_dims #768,5-->16, 20-->32
        self.audio_model = AuViSubNet(self.audio_dim, args.a_lstm_hidden_size, args.audio_out, \
                            num_layers=args.a_lstm_layers, dropout=args.a_lstm_dropout)
        self.video_model = AuViSubNet(self.video_dim, args.v_lstm_hidden_size, args.video_out, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)
        
        ###P-1 generative prompts### 1. 生成提示（generative prompts）：引导缺失模态特征生成
        self.tlen, self.alen, self.vlen = args.seq_lens #mosi:(50,375,500) mosei:(50, 500, 375)
        self.prompt_length = args.prompt_length
        self.prompt_dim = args.prompt_dim
        generative_prompt = torch.randn(3, self.prompt_dim, self.prompt_length)#(3,30,16)
        self.generative_prompt = nn.Parameter(generative_prompt)#可学习参数，在训练过程中不断优化

        self.l2a = MLPLayer(self.text_dim, self.prompt_dim)
        self.l2v = MLPLayer(self.text_dim, self.prompt_dim)
        self.v2a = MLPLayer(self.video_dim, self.prompt_dim)
        self.v2l = MLPLayer(self.video_dim, self.prompt_dim)
        self.a2v = MLPLayer(self.audio_dim, self.prompt_dim)
        self.a2l = MLPLayer(self.audio_dim, self.prompt_dim)

        self.l_ap = MLPLayer(self.prompt_length + self.alen, self.tlen, True)#(16+375,50)
        self.l_vp = MLPLayer(self.prompt_length + self.vlen, self.tlen, True)#(16+500,50)
        self.l_avp = MLPLayer(
            self.prompt_length + self.alen + self.vlen, self.tlen, True
        )#(16+375+500,50)

        self.a_lp = MLPLayer(self.prompt_length + self.tlen, self.alen, True)
        self.a_vp = MLPLayer(self.prompt_length + self.vlen, self.alen, True)
        self.a_lvp = MLPLayer(
            self.prompt_length + self.tlen + self.vlen, self.alen, True
        )

        self.v_ap = MLPLayer(self.prompt_length + self.alen, self.vlen, True)
        self.v_lp = MLPLayer(self.prompt_length + self.tlen, self.vlen, True)
        self.v_alp = MLPLayer(
            self.prompt_length + self.alen + self.tlen, self.vlen, True
        )

        ###P-2 modality-signal prompts 缺失信号提示（modality-signal prompts）：标记模态“存在/缺失”状态
        self.promptl_m = nn.Parameter(torch.randn(self.prompt_dim, self.tlen))#(30,50)
        self.prompta_m = nn.Parameter(torch.randn(self.prompt_dim, self.alen))#(30,375)
        self.promptv_m = nn.Parameter(torch.randn(self.prompt_dim, self.vlen))#(30,500)
        self.promptl_nm = nn.Parameter(torch.randn(self.prompt_dim, self.tlen))
        self.prompta_nm = nn.Parameter(torch.randn(self.prompt_dim, self.alen))
        self.promptv_nm = nn.Parameter(torch.randn(self.prompt_dim, self.vlen))

        ###P-3 missing-type prompts
        self.missing_type_prompt = nn.Parameter(
            torch.randn(3, self.prompt_length, self.prompt_dim)
        )#(3,16,30)
        self.m_a = nn.Parameter(torch.randn(self.alen, 2 * self.prompt_dim))#(375,60)
        self.m_v = nn.Parameter(torch.randn(self.vlen, 2 * self.prompt_dim))#(500,60)
        self.m_l = nn.Parameter(torch.randn(self.tlen, 2 * self.prompt_dim))#(50,60)

        # the post_fusion layers
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)#768+32+16 --> 128
        self.post_fusion_layer_1 = nn.Linear(args.text_out + args.video_out + args.audio_out, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(args.text_out, args.post_text_dim) # 768 --> 64
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim) # 64 --> 64
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(args.audio_out, args.post_audio_dim)# 16 --> 16
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 16-->16
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(args.video_out, args.post_video_dim) # 32 --> 32
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)# 32 --> 32
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)
    
     #生成缺失模态特征（生成提示 + 缺失信号提示）
    def get_complete_data(self, x_l, x_a, x_v, missing_mode):#(3,50) (5,375)  (20,500)
        x_l, x_a, x_v = x_l.unsqueeze(dim=0), x_a.unsqueeze(dim=0), x_v.unsqueeze(dim=0)#(1,3,50) (1,5,375) (1,20,500)
        if missing_mode == 0:
            x_l = torch.cat(
                [self.generative_prompt[0, :, :], self.a2l(x_a)[0], self.v2l(x_v)[0]],
                dim=1,
            ).unsqueeze(dim=0)
            x_l = self.l_avp(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m
            x_a = x_a + self.prompta_nm #(5,375) +(30,50)
            x_v = x_v + self.promptv_nm #(20,500)
        elif missing_mode == 1:
            x_a = torch.cat(
                [self.generative_prompt[1, :, :], self.l2a(x_l)[0], self.v2a(x_v)[0]],
                dim=1,
            ).unsqueeze(dim=0)
            x_a = self.a_lvp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m
            x_v = self.proj_v(x_v) + self.promptv_nm
            x_l = self.proj_l(x_l) + self.promptl_nm
        elif missing_mode == 2:
            x_v = torch.cat(
                [self.generative_prompt[2, :, :], self.l2v(x_l)[0], self.a2v(x_a)[0]],
                dim=1,
            ).unsqueeze(dim=0)
            x_v = self.v_alp(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_l = self.proj_l(x_l) + self.promptl_nm
            x_a = self.proj_a(x_a) + self.prompta_nm
        elif missing_mode == 3:
            x_l = torch.cat(
                [self.generative_prompt[0, :, :], self.v2l(x_v)[0]], dim=1
            ).unsqueeze(dim=0)#(1,30,16+500)
            x_a = torch.cat(
                [self.generative_prompt[1, :, :], self.v2a(x_v)[0]], dim=1
            ).unsqueeze(dim=0)#(1,30,16+500)
            x_l = self.l_vp(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m #(1,30,50)
            x_a = self.a_vp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m #(1,30,375)
            x_v = self.proj_v(x_v) + self.promptv_nm #(1,30,500)
        elif missing_mode == 4:
            x_l = torch.cat(
                [self.generative_prompt[0, :, :], self.a2l(x_a)[0]], dim=1
            ).unsqueeze(dim=0)
            x_v = torch.cat(
                [self.generative_prompt[2, :, :], self.a2v(x_a)[0]], dim=1
            ).unsqueeze(dim=0)
            x_l = self.l_ap(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m
            x_v = self.v_ap(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_a = self.proj_a(x_a) + self.prompta_nm
        elif missing_mode == 5:
            x_a = torch.cat(
                [self.generative_prompt[1, :, :], self.l2a(x_l)[0]], dim=1
            ).unsqueeze(dim=0)
            x_v = torch.cat(
                [self.generative_prompt[2, :, :], self.l2v(x_l)[0]], dim=1
            ).unsqueeze(dim=0)
            x_a = self.a_lp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m
            x_v = self.v_lp(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_l = self.proj_l(x_l) + self.promptl_nm
        else:
            x_a = self.proj_a(x_a) + self.prompta_nm
            x_l = self.proj_l(x_l) + self.promptl_nm
            x_v = self.proj_v(x_v) + self.promptv_nm

        return x_l, x_a, x_v
    
    #生成缺失类型矩阵（缺失类型提示基础）缺失类型投影矩阵（M_P）
    def get_proj_matrix(self):#(7,30,60)
        a_v_l = (
            self.prompta_nm @ self.m_a #(d_p,l_a) (l_a,2*d_p)
            + self.promptv_nm @ self.m_v
            + self.promptl_nm @ self.m_l
        ).unsqueeze(dim=0) #(1,30,60)
        am_v_l = (
            self.prompta_m @ self.m_a
            + self.promptv_nm @ self.m_v
            + self.promptl_nm @ self.m_l
        ).unsqueeze(dim=0)
        a_vm_l = (
            self.prompta_nm @ self.m_a
            + self.promptv_m @ self.m_v
            + self.promptl_nm @ self.m_l
        ).unsqueeze(dim=0)
        a_v_lm = (
            self.prompta_nm @ self.m_a
            + self.promptv_nm @ self.m_v
            + self.promptl_m @ self.m_l
        ).unsqueeze(dim=0)
        am_vm_l = (
            self.prompta_m @ self.m_a
            + self.promptv_m @ self.m_v
            + self.promptl_nm @ self.m_l
        ).unsqueeze(dim=0)
        am_v_lm = (
            self.prompta_m @ self.m_a
            + self.promptv_nm @ self.m_v
            + self.promptl_m @ self.m_l
        ).unsqueeze(dim=0)
        a_vm_lm = (
            self.prompta_nm @ self.m_a
            + self.promptv_m @ self.m_v
            + self.promptl_m @ self.m_l
        ).unsqueeze(dim=0)
        self.mp = torch.cat(
            [a_v_lm, am_v_l, a_vm_l, am_v_lm, a_vm_lm, am_vm_l, a_v_l], dim=0
        )#(7,30,60)

    def forward(self, text, audio, video, missing_mode):
        audio, audio_lengths = audio #(32,375,5)
        video, video_lengths = video #(32,500,20)
        text_raw = text #(32,3,50)
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        video_lengths = video_lengths.cpu().to(torch.int64)


        mask_len = torch.sum(text[:,1,:], dim=1, keepdim=True)
        text_lengths = mask_len.squeeze().int().detach().cpu()
        text = self.text_model(text)[:,0,:]#[32,768]
        text_bert = self.text_model(text)#[32,50,768]
        
        ###P-1
        s_l = text_raw #[32,3,50]
        s_a = audio.transpose(1, 2)#(32,5,375)
        s_v = video.transpose(1, 2)#(32,20,500)
        
        # 步骤2：缺失模态生成（生成提示+缺失信号提示）
        ss_l, ss_a, ss_v = None, None, None
        for idx in range(len(s_l)):
            s_l_temp, s_a_temp, s_v_temp = self.get_complete_data(
                s_l[idx], s_a[idx], s_v[idx], missing_mode[idx]
            )
            if ss_l is None:
                ss_l = s_l_temp
                ss_a = s_a_temp
                ss_v = s_v_temp
            else:
                ss_l = torch.cat([ss_l, s_l_temp], dim=0) #(32,30,50)
                ss_a = torch.cat([ss_a, s_a_temp], dim=0) #(32,30,375)
                ss_v = torch.cat([ss_v, s_v_temp], dim=0) #(32,30,500)

        proj_x_a = ss_a.permute(2, 0, 1)#(32,30,375)-->(375,32,30)
        proj_x_v = ss_v.permute(2, 0, 1)#(32,30,500)-->(500,32,30)
        proj_x_l = ss_l.permute(2, 0, 1)#(32,30,50)-->(50,32,30)


        if self.aligned:
            audio = self.audio_model(audio, text_lengths)
            video = self.video_model(video, text_lengths)
        else:
            audio = self.audio_model(audio, audio_lengths) # [32,16]
            video = self.video_model(video, video_lengths) # [32,32]

        
        # fusion
        fusion_h = torch.cat([text, audio, video], dim=-1)
        fusion_h = self.post_fusion_dropout(fusion_h)
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False)
        # text
        text_h = self.post_text_dropout(text)
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False)
        # audio
        audio_h = self.post_audio_dropout(audio)
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False)
        # vision
        video_h = self.post_video_dropout(video)
        video_h = F.relu(self.post_video_layer_1(video_h), inplace=False)

        # classifier-fusion
        x_f = F.relu(self.post_fusion_layer_2(fusion_h), inplace=False)
        output_fusion = self.post_fusion_layer_3(x_f)

        # classifier-text
        x_t = F.relu(self.post_text_layer_2(text_h), inplace=False)
        output_text = self.post_text_layer_3(x_t)

        # classifier-audio
        x_a = F.relu(self.post_audio_layer_2(audio_h), inplace=False)
        output_audio = self.post_audio_layer_3(x_a)

        # classifier-vision
        x_v = F.relu(self.post_video_layer_2(video_h), inplace=False)
        output_video = self.post_video_layer_3(x_v)

        res = {
            'M': output_fusion, 
            'T': output_text,
            'A': output_audio,
            'V': output_video,
            'Feature_t': text_h,
            'Feature_a': audio_h,
            'Feature_v': video_h,
            'Feature_f': fusion_h,
        }
        return res


class MLPLayer(nn.Module):
    def __init__(self, dim, embed_dim, is_Fusion=False):
        super().__init__()
        if is_Fusion:
            self.conv = nn.Conv1d(dim, embed_dim, kernel_size=1, padding=0)
        else:
            self.conv = nn.Conv1d(dim, embed_dim, kernel_size=1, padding=0)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.conv(x))
