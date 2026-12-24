# self supervised multimodal multi-task learning network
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

__all__ = ['MMPromptModel']


class MMPromptModel(nn.Module):
    def __init__(self, args):
        super(MMPromptModel, self).__init__()
        #1- text audio vision subnets
        self.aligned = args.need_data_aligned
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)
        text_in, audio_in, video_in = args.feature_dims #768--30,5-->16, 20-->32
        self.text_model2 = AuViSubNet(text_in, args.t_lstm_hidden_size, 30, \
                            num_layers=args.t_lstm_layers, dropout=args.t_lstm_dropout)
        self.audio_model = AuViSubNet(audio_in, args.a_lstm_hidden_size,30, \
                            num_layers=args.a_lstm_layers, dropout=args.a_lstm_dropout)
        self.video_model = AuViSubNet(video_in, args.v_lstm_hidden_size, 30, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)

        #2- text-audio-vision  transformers 
        self.num_heads = args.num_heads
        self.layers = args.layers
        self.attn_dropout = args.attn_dropout
        self.relu_dropout = args.relu_dropout
        self.res_dropout = args.res_dropout
        self.embed_dropout = args.embed_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.attn_mask = args.attn_mask
        self.text_dim, self.audio_dim, self.video_dim = args.feature_dims #768,5-->16, 20-->32
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3)
        
        ###P-1 generative prompts
        self.tlen, self.alen, self.vlen = args.seq_lens #mosi:(50,375,500) mosei:(50, 500, 375)
        self.prompt_length = args.prompt_length
        self.prompt_dim = args.prompt_dim
        #generative_prompt = torch.randn(3, self.prompt_dim, self.prompt_length)#(3,30,16)
        generative_prompt_t = torch.randn(self.text_dim, self.prompt_length)
        generative_prompt_a = torch.randn(self.audio_dim, self.prompt_length)
        generative_prompt_v = torch.randn(self.video_dim, self.prompt_length)
        self.generative_prompt_t = nn.Parameter(generative_prompt_t)
        self.generative_prompt_a = nn.Parameter(generative_prompt_a)
        self.generative_prompt_v = nn.Parameter(generative_prompt_v)
        #self.generative_prompt = nn.Parameter(generative_prompt)

        self.l2a = MLPLayer(self.text_dim, self.audio_dim)
        self.l2v = MLPLayer(self.text_dim, self.video_dim)
        self.v2a = MLPLayer(self.video_dim, self.audio_dim)
        self.v2l = MLPLayer(self.video_dim, self.text_dim)
        self.a2v = MLPLayer(self.audio_dim, self.video_dim)
        self.a2l = MLPLayer(self.audio_dim, self.text_dim)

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

        ###P-2 modality-signal prompts
        self.promptl_m = nn.Parameter(torch.randn(self.text_dim, self.tlen))#(768,50)
        self.prompta_m = nn.Parameter(torch.randn(self.audio_dim, self.alen))#(5,375)
        self.promptv_m = nn.Parameter(torch.randn(self.video_dim, self.vlen))#(20,500)
        self.promptl_nm = nn.Parameter(torch.randn(self.text_dim, self.tlen))
        self.prompta_nm = nn.Parameter(torch.randn(self.audio_dim, self.alen))
        self.promptv_nm = nn.Parameter(torch.randn(self.video_dim, self.vlen))

        self.promptl_m_c = nn.Parameter(torch.randn(self.prompt_dim, self.tlen))#(30,50)
        self.prompta_m_c = nn.Parameter(torch.randn(self.prompt_dim, self.alen))#(30,375)
        self.promptv_m_c = nn.Parameter(torch.randn(self.prompt_dim, self.vlen))#(30,500)
        self.promptl_nm_c = nn.Parameter(torch.randn(self.prompt_dim, self.tlen))
        self.prompta_nm_c = nn.Parameter(torch.randn(self.prompt_dim, self.alen))
        self.promptv_nm_c = nn.Parameter(torch.randn(self.prompt_dim, self.vlen))


        ###P-3 missing-type prompts
        self.missing_type_prompt = nn.Parameter(
            torch.randn(3, self.prompt_length, self.prompt_dim)
        )#(3,16,30)
        self.m_a = nn.Parameter(torch.randn(self.alen, self.prompt_dim))#(375,30)
        self.m_v = nn.Parameter(torch.randn(self.vlen, self.prompt_dim))#(500,30)
        self.m_l = nn.Parameter(torch.randn(self.tlen, self.prompt_dim))#(50,30)

        # 3-fusion
        # the post_fusion layers
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)#(768+32+16 --> 128) (30+30+30-->128)
        self.post_fusion_layer_1 = nn.Linear(180, args.post_fusion_dim)
        # self.post_fusion_layer_1 = nn.Linear(90, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(30 + 30, args.post_text_dim) # (768 --> 64) (30-->64)
        #self.post_text_layer_1 = nn.Linear(30, args.post_text_dim) 
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim) # 64 --> 64
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(30 + 30, args.post_audio_dim)# 16 --> 16 (60-->16)
        #self.post_audio_layer_1 = nn.Linear(30, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 16-->16
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(30 + 30, args.post_video_dim) # 32 --> 32 (60-->32)
        #self.post_video_layer_1 = nn.Linear(30, args.post_video_dim)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)# 32 --> 32
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)
    
    def get_network(self, self_type="l", layers=-1):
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
    
    def get_complete_data(self, x_l, x_a, x_v, missing_mode):#l:(768,50)  a:(5,375)  v: (20,500)
        x_l, x_a, x_v = x_l.unsqueeze(dim=0), x_a.unsqueeze(dim=0), x_v.unsqueeze(dim=0)#(1,768,50) (1,5,375) (1,20,500)
        if missing_mode == 0:#(768,16) (768,375) (768,500)
            x_l = torch.cat(
                [self.generative_prompt_t , self.a2l(x_a)[0], self.v2l(x_v)[0]],
                dim=1,
            ).unsqueeze(dim=0) #(1,768,16+375+500)
            x_l = self.l_avp(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m #(768,50)
            x_a = x_a + self.prompta_nm #(5,375) +(5,375)
            x_v = x_v + self.promptv_nm #(20,500) + (20,500)
        elif missing_mode == 1:
            x_a = torch.cat(
                [self.generative_prompt_a, self.l2a(x_l)[0], self.v2a(x_v)[0]],
                dim=1,
            ).unsqueeze(dim=0)
            x_a = self.a_lvp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m
            x_v = x_v + self.promptv_nm
            x_l = x_l + self.promptl_nm
        elif missing_mode == 2:#(60,16) (60,50) (60,375)
            x_v = torch.cat(
                [self.generative_prompt_v, self.l2v(x_l)[0], self.a2v(x_a)[0]],
                dim=1,
            ).unsqueeze(dim=0) #(1,60,16+50+375)
            x_v = self.v_alp(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m #(1,30,500)
            x_l = x_l + self.promptl_nm #(1,30,50)
            x_a = x_a + self.prompta_nm #(1,30,375)
        elif missing_mode == 3:
            x_l = torch.cat(
                [self.generative_prompt_t, self.v2l(x_v)[0]], dim=1
            ).unsqueeze(dim=0)#(1,768,16+500)
            x_a = torch.cat(
                [self.generative_prompt_a, self.v2a(x_v)[0]], dim=1
            ).unsqueeze(dim=0)#(1,5,16+500)
            x_l = self.l_vp(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m #(1,30,50)
            x_a = self.a_vp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m #(1,30,375)
            x_v = x_v + self.promptv_nm #(1,30,500)
        elif missing_mode == 4:
            x_l = torch.cat(
                [self.generative_prompt_t, self.a2l(x_a)[0]], dim=1
            ).unsqueeze(dim=0)
            x_v = torch.cat(
                [self.generative_prompt_v, self.a2v(x_a)[0]], dim=1
            ).unsqueeze(dim=0)
            x_l = self.l_ap(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m
            x_v = self.v_ap(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_a = x_a + self.prompta_nm
        elif missing_mode == 5:
            x_a = torch.cat(
                [self.generative_prompt_a, self.l2a(x_l)[0]], dim=1
            ).unsqueeze(dim=0)
            x_v = torch.cat(
                [self.generative_prompt_v, self.l2v(x_l)[0]], dim=1
            ).unsqueeze(dim=0)
            x_a = self.a_lp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m
            x_v = self.v_lp(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_l = x_l + self.promptl_nm
        else:
            x_a = x_a + self.prompta_nm
            x_l = x_l + self.promptl_nm
            x_v = x_v + self.promptv_nm

        return x_l, x_a, x_v
    
    def get_proj_matrix(self):#(7,30,30)
        a_v_l = (
            self.prompta_nm_c @ self.m_a #(d_p,l_a) (l_a,d_p)
            + self.promptv_nm_c @ self.m_v
            + self.promptl_nm_c @ self.m_l
        ).unsqueeze(dim=0) #(1,30,30)
        am_v_l = (
            self.prompta_m_c @ self.m_a
            + self.promptv_nm_c @ self.m_v
            + self.promptl_nm_c @ self.m_l
        ).unsqueeze(dim=0)
        a_vm_l = (
            self.prompta_nm_c @ self.m_a
            + self.promptv_m_c @ self.m_v
            + self.promptl_nm_c @ self.m_l
        ).unsqueeze(dim=0)
        a_v_lm = (
            self.prompta_nm_c @ self.m_a
            + self.promptv_nm_c @ self.m_v
            + self.promptl_m_c @ self.m_l
        ).unsqueeze(dim=0)
        am_vm_l = (
            self.prompta_m_c @ self.m_a
            + self.promptv_m_c @ self.m_v
            + self.promptl_nm_c @ self.m_l
        ).unsqueeze(dim=0)
        am_v_lm = (
            self.prompta_m_c @ self.m_a
            + self.promptv_nm_c @ self.m_v
            + self.promptl_m_c @ self.m_l
        ).unsqueeze(dim=0)
        a_vm_lm = (
            self.prompta_nm_c @ self.m_a
            + self.promptv_m_c @ self.m_v
            + self.promptl_m_c @ self.m_l
        ).unsqueeze(dim=0)
        self.mp = torch.cat(
            [a_v_lm, am_v_l, a_vm_l, am_v_lm, a_vm_lm, am_vm_l, a_v_l], dim=0
        )#(7,30,30)

    def forward(self, text, audio, video, missing_mode):
        audio, audio_lengths = audio #(32,375,5)
        video, video_lengths = video #(32,500,20)
        text_raw = text #(32,3,50)
        text_bert = self.text_model(text)#[32,50,768]
        
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        video_lengths = video_lengths.cpu().to(torch.int64)
        mask_len = torch.sum(text[:,1,:], dim=1, keepdim=True)#(b,1)
        text_lengths = mask_len.squeeze().int().detach().cpu()
 
        ###P-1 generative prompt
        s_l = text_bert.transpose(1,2) #[32,50,768]-->[B,768,50]
        s_a = audio.transpose(1, 2)#(32,5,375)
        s_v = video.transpose(1, 2)#(32,20,500)

        #missing_mode = [6 for _ in range(s_l.size(0))]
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
                ss_l = torch.cat([ss_l, s_l_temp], dim=0) #(32,768,50)
                ss_a = torch.cat([ss_a, s_a_temp], dim=0) #(32,5,375)
                ss_v = torch.cat([ss_v, s_v_temp], dim=0) #(32,20,500)

        proj_x_l = ss_l.permute(0, 2, 1)#(32,768,50)-->(B,L,D)
        proj_x_a = ss_a.permute(0, 2, 1)#(32,5,375)-->(B,L,D)
        proj_x_v = ss_v.permute(0, 2, 1)#(32,20,500)-->(B,L,D)


        ###Structure 2 --> LSTM +Missing Type Prompt
        text_lengths = (proj_x_l.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        audio_lengths = (proj_x_a.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        video_lengths = (proj_x_v.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        text_lengths =  text_lengths.cpu().to(torch.int64)
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        video_lengths = video_lengths.cpu().to(torch.int64)
        if self.aligned:
            text_early ,v_hidden = self.text_model2(proj_x_l, text_lengths)
            audio_early, a_hidden = self.audio_model(proj_x_a, text_lengths)
            video_early, v_hidden = self.video_model(proj_x_v, text_lengths)
        else:
            text_early, t_hidden  = self.text_model2(proj_x_l, text_lengths)#(32,50,768)-->(32,50,30)|(32,30) 
            audio_early, a_hidden  = self.audio_model(proj_x_a, audio_lengths)#(32,375,5) -->(32,375,30)|(32,30)
            video_early, v_hidden  = self.video_model(proj_x_v, video_lengths)#(32,500,20) --> (32,500,30)|(32,30)(32,96,30)
    

        self.get_proj_matrix()
        batch_prompt = None
        for idx in range(len(text_raw)):
            if batch_prompt is None:#(3,16,30)
                batch_prompt = torch.matmul(
                    self.missing_type_prompt, self.mp[missing_mode[idx]]
                ).unsqueeze(dim=0)#(3,16,30)*(30,30)-->(3,16,30)
            else:
                batch_prompt = torch.cat(
                    [
                        batch_prompt,
                        torch.matmul(
                            self.missing_type_prompt, self.mp[missing_mode[idx]]
                        ).unsqueeze(dim=0),
                    ],
                    dim=0,
                )
        batch_prompt = batch_prompt.transpose(0, 1)#(32,3,16,30)-->(3,32,16,30) b=32


        ###Structure 3--Transformer
        # (50,B,30) (B,16,30)-->(16,B,30) (l,a,v)(0,1,2)  #(32,768,50)(B,D,L)
        text_early = text_early.permute(1, 0, 2)#(B,L,D)-->(L,B,D)
        audio_early = audio_early.permute(1, 0, 2)#(32,5,375)-->(L,B,D)
        video_early = video_early.permute(1, 0, 2)#(32,20,500)-->(L,B,D)

        h_l = torch.cat([text_early, batch_prompt[0].transpose(0, 1)], dim=0) #(50+16,16,30)
        h_l = self.trans_l_mem(h_l)#[66,16,30]
        if type(h_l) == tuple:
            h_l = h_l[0]
        last_h_l = last_hl = h_l[-1] #(16,30)
        last_h_l =  torch.cat([last_h_l, t_hidden], dim=-1) #(16,30+30)

        #(50,32,768) (16,32,768)
        h_a = torch.cat([audio_early, batch_prompt[1].transpose(0,1)], dim=0) #(375+16,16,30)
        h_a = self.trans_a_mem(h_a) #(391,16,30)
        if type(h_a) == tuple:
            h_a = h_a[0]
        last_h_a = last_ha = h_a[-1] #(16,30)
        last_h_a =  torch.cat([last_h_a, a_hidden], dim=-1) #(16,30+30)

        h_v = torch.cat([video_early, batch_prompt[2].transpose(0,1)], dim=0) #(500+16,16,30)
        h_v = self.trans_v_mem(h_v) #(516,16,30)
        if type(h_v) == tuple:
            h_v = h_v[0]
        last_h_v = last_hv = h_v[-1] #(16,30)
        last_h_v =  torch.cat([last_h_v, v_hidden], dim=-1) #(16,30+30)

        
        #Structure 4 -- fusion
        fusion_h = torch.cat([last_h_l, last_h_a, last_h_v], dim=-1)
        fusion_h = self.post_fusion_dropout(fusion_h)
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False) #(B,128)
        # text
        text_h = self.post_text_dropout(last_h_l)
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False)
        # audio
        audio_h = self.post_audio_dropout(last_h_a)
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False)
        # vision
        video_h = self.post_video_dropout(last_h_v)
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
        output, final_states = self.rnn(packed_sequence)#[0]:(1,32,32) [1]:(1,32,32)
        output, _ = pad_packed_sequence(output, batch_first=True)  # (B, L, H)(32,30,128)

        h1 = self.dropout(final_states[0].squeeze())
        h2 = self.dropout(output)
        #y_1 = self.linear_1(h1) #(32,30)
        y_1 = self.linear_1(h1[-1]) #two floor(B,D)
        y_2 = self.linear_1(h2) #(32,80,30)
        return y_2, y_1