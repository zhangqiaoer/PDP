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

__all__ = ['MMPromptModel_02']


class MMPromptModel_02(nn.Module):
    def __init__(self, args):
        super(MMPromptModel_02, self).__init__()
        self.aligned = args.need_data_aligned
        self.tlen_original, self.alen_original, self.vlen_original = args.seq_lens #mosi:(50,375,500) mosei:(50, 500, 375)
        self.text_dim_original, self.audio_dim_original, self.video_dim_original = args.feature_dims #768,5, 20
       
        #1- text audio vision subnets
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)
        # text_in, audio_in, video_in = args.feature_dims #768,5, 20
        self.prompt_length = args.prompt_length #16
        #args.prompt_dim = 30
        self.prompt_dim = 64 # 64
        text_in, audio_in, video_in = self.prompt_dim,self.prompt_dim,self.prompt_dim #128--128,128-->32, 128-->64
        self.text_model2 = AuViSubNet(text_in, args.t_lstm_hidden_size, self.prompt_dim, \
                            num_layers=args.t_lstm_layers, dropout=args.t_lstm_dropout)
        self.audio_model = AuViSubNet(audio_in, args.a_lstm_hidden_size,self.prompt_dim, \
                            num_layers=args.a_lstm_layers, dropout=args.a_lstm_dropout)
        self.video_model = AuViSubNet(video_in, args.v_lstm_hidden_size, self.prompt_dim, \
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
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3)
        
        ###P-1 generative prompts
        self.tlen, self.alen, self.vlen = 64, 64, 64#64,64,64
        # Prompt for missing modalities
        self.text_prompt = nn.Parameter(torch.randn(1, self.tlen, self.prompt_dim))#modality_length, embed_dim:128
        self.audio_prompt = nn.Parameter(torch.randn(1, self.alen, self.prompt_dim))
        self.video_prompt = nn.Parameter(torch.randn(1, self.vlen, self.prompt_dim))
        # Linear layers for Modality Dimension Compression
        self.text_proj =  nn.Linear(self.text_dim_original, self.prompt_dim)  # Text: [32, 50, 768] -> [32, 50, embed_dim]
        self.audio_proj = nn.Linear(self.audio_dim_original,self.prompt_dim)  # Audio: [32, 375, 5] -> [32, 375, embed_dim]
        self.video_proj = nn.Linear(self.video_dim_original, self.prompt_dim)  # Video: [32, 500, 20] -> [32, 500, embed_dim]
        # Modality Length Align
        self.text_pool = nn.Conv1d(self.tlen_original, self.tlen, kernel_size=1)  # Text: [32, 50, 128] -> [32, 64, 128]
        self.audio_pool = nn.Conv1d(self.alen_original, self.alen, kernel_size=3, stride=1, padding=1)  # Audio: [32,375, 128] -> [32, 64, 128]
        self.video_pool = nn.Conv1d(self.vlen_original, self.vlen, kernel_size=3, stride=1, padding=1)  # Video: [32,500,128] -> [32, 64, 128]
        # Genarative Transformer
        self.cross_modal_transformerT = self.get_network(self_type="cross_prompt_t", layers=3)
        self.cross_modal_transformerA = self.get_network(self_type="cross_prompt_a", layers=3)
        self.cross_modal_transformerV = self.get_network(self_type="cross_prompt_v", layers=3)
        self.audio_trans_model = AuViSubNet(audio_in, args.a_lstm_hidden_size,self.prompt_dim, \
                            num_layers=args.a_lstm_layers, dropout=args.a_lstm_dropout)
        self.video_trans_model = AuViSubNet(video_in, args.v_lstm_hidden_size, self.prompt_dim, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)
        self.v2t = MLPLayer(self.vlen + self.tlen,  self.tlen)
        self.v2a = MLPLayer(self.vlen + self.alen,  self.alen)
        self.a2t = MLPLayer(self.alen + self.tlen, self.tlen)
        self.a2v = MLPLayer(self.alen + self.vlen, self.vlen)
        self.av2t = MLPLayer(self.alen + self.vlen + self.tlen, self.tlen)

        ###P-2 modality-signal prompts
        self.promptl_m = nn.Parameter(torch.randn(32,self.prompt_dim, self.tlen))#(64,64)
        self.prompta_m = nn.Parameter(torch.randn(32,self.prompt_dim, self.alen))#(64,64)
        self.promptv_m = nn.Parameter(torch.randn(32,self.prompt_dim, self.vlen))#(64,64)
        self.promptl_nm = nn.Parameter(torch.randn(32,self.prompt_dim, self.tlen))
        self.prompta_nm = nn.Parameter(torch.randn(32,self.prompt_dim, self.alen))
        self.promptv_nm = nn.Parameter(torch.randn(32,self.prompt_dim, self.vlen))
        self.promptl_m_c = nn.Parameter(torch.randn(self.prompt_dim, self.tlen))#(64,64)
        self.prompta_m_c = nn.Parameter(torch.randn(self.prompt_dim, self.alen))#(64,64)
        self.promptv_m_c = nn.Parameter(torch.randn(self.prompt_dim, self.vlen))#(64,64)
        self.promptl_nm_c = nn.Parameter(torch.randn(self.prompt_dim, self.tlen))
        self.prompta_nm_c = nn.Parameter(torch.randn(self.prompt_dim, self.alen))
        self.promptv_nm_c = nn.Parameter(torch.randn(self.prompt_dim, self.vlen))


        ###P-3 missing-type prompts
        self.missing_type_prompt = nn.Parameter(
            torch.randn(3, self.prompt_length, self.prompt_dim)
        )#(3,16,32)
        self.m_a = nn.Parameter(torch.randn(self.alen, self.prompt_dim))#(64,32)
        self.m_v = nn.Parameter(torch.randn(self.vlen, self.prompt_dim))#(64,32)
        self.m_l = nn.Parameter(torch.randn(self.tlen, self.prompt_dim))#(64,32)

        # 3-fusion
        # the post_fusion layers
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)#(768+32+16 --> 128) (32+32+32-->128)
        self.post_fusion_layer_1 = nn.Linear(self.prompt_dim*6, args.post_fusion_dim)
        # self.post_fusion_layer_1 = nn.Linear(90, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(self.prompt_dim*2, args.post_text_dim) # (64-->64)
        #self.post_text_layer_1 = nn.Linear(30, args.post_text_dim) 
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim) # 64 --> 64
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(self.prompt_dim*2, args.post_audio_dim)# (64-->16)
        #self.post_audio_layer_1 = nn.Linear(30, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 16-->16
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(self.prompt_dim*2, args.post_video_dim) # (64-->32)
        #self.post_video_layer_1 = nn.Linear(30, args.post_video_dim)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)# 32 --> 32
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)

    
    def get_network(self, self_type="l", layers=-1):
        if self_type in ["l", "al", "vl"]:
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type in ["a", "la", "va"]:
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout_a
        elif self_type in ["v", "lv", "av"]:
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout_v
        elif self_type == "l_mem":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "a_mem":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "v_mem":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "cross_prompt_t":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "cross_prompt_a":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "cross_prompt_v":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        else:
            raise ValueError("Unknown network type")

        return TransformerEncoder(
            embed_dim=embed_dim,
            #num_heads=self.num_heads,
            num_heads=8,
            layers=max(self.layers, layers),
            attn_dropout=attn_dropout,
            relu_dropout=self.relu_dropout,
            res_dropout=self.res_dropout,
            embed_dropout=self.embed_dropout,
            attn_mask=self.attn_mask,
        )
    
    def generate_complete_data(self, x_l, x_a, x_v, missing_mode):
        x_l, x_a, x_v = x_l.unsqueeze(dim=0), x_a.unsqueeze(dim=0), x_v.unsqueeze(dim=0)#(1,L,D) (1,L,D) (1,L,D)
        text_emb = x_l.permute(1,0,2) #(1,64,128)(B,L,D)-->(L,B,D)
        audio_emb = x_a.permute(1,0,2)  #(1,64,128)-->(64,1,128)
        video_emb = x_v.permute(1,0,2) #(1,64,128)-->(64,1,128)
        #Generate
        if missing_mode == 0:#(-T,A,V)
            text_query = self.text_prompt.permute(1, 0, 2) # 扩展为 (1, L, D)-->(L,1,D)
            key_value = torch.cat([audio_emb,video_emb], dim=0)
            text_output = self.cross_modal_transformerT(text_query, key_value, key_value)#(L,1,D)
            #generated_text = self.text_decoder(text_output).permute(1, 2, 0) + self.promptl_m_c#(1,D,L)
            generated_text = text_output.permute(1, 2, 0) + self.promptl_m_c#(1,D,L)
            generated_video = video_emb.permute(1, 2, 0)  + self.promptv_nm_c
            generated_audio = audio_emb.permute(1, 2, 0) + self.prompta_nm_c
        elif missing_mode == 1:#(T,-A,V)
            audio_query = self.audio_prompt.permute(1, 0, 2)
            key_value = torch.cat([text_emb,video_emb], dim=0)
            audio_output = self.cross_modal_transformerA(audio_query, key_value, key_value)
            #generated_audio = self.audio_decoder(audio_output).permute(1, 2, 0) + self.prompta_m_c
            generated_audio = audio_output.permute(1, 2, 0) + self.prompta_m_c
            generated_text = text_emb.permute(1, 2, 0) + self.promptl_nm_c
            generated_video = video_emb.permute(1, 2, 0) + self.promptv_nm_c
        elif missing_mode == 2:#(T,A,-V)
            video_query = self.video_prompt.permute(1, 0, 2) #(64,1,128)
            key_value = torch.cat([text_emb,audio_emb], dim=0)#(128,1,128)
            video_output = self.cross_modal_transformerV(video_query, key_value, key_value)#(64,1,128)==query
            # generated_video = self.video_decoder(video_output).permute(1, 2, 0) + self.promptv_m_c
            generated_video = video_output.permute(1, 2, 0) + self.promptv_m_c
            generated_text = text_emb.permute(1, 2, 0) + self.promptl_nm_c
            generated_audio = audio_emb.permute(1, 2, 0) + self.prompta_nm_c
        elif missing_mode == 3:#(-T,-A,V)
            t_query = self.text_prompt.permute(1, 0, 2)
            a_query = self.audio_prompt.permute(1, 0, 2)
            text_output = self.cross_modal_transformerT(t_query, video_emb, video_emb)
            audio_output = self.cross_modal_transformerA(a_query, video_emb, video_emb)
            #generated_audio = self.audio_decoder(audio_output).permute(1, 2, 0) + self.prompta_m_c
            #generated_text = self.text_decoder(text_output).permute(1, 2, 0) + self.promptl_m_c
            generated_audio = audio_output.permute(1, 2, 0) + self.prompta_m_c
            generated_text = text_output.permute(1, 2, 0) + self.promptl_m_c
            generated_video = video_emb.permute(1, 2, 0) + self.promptv_nm_c
        elif missing_mode == 4:#(-T,A,-V)
            t_query = self.text_prompt.permute(1, 0, 2)
            v_query = self.video_prompt.permute(1, 0, 2)
            text_output = self.cross_modal_transformerT(t_query, audio_emb, audio_emb)
            video_output = self.cross_modal_transformerV(v_query, audio_emb, audio_emb)
            #generated_video = self.video_decoder(video_output).permute(1, 2, 0) + self.promptv_m_c
            #generated_text = self.text_decoder(text_output).permute(1, 2, 0) + self.promptl_m_c
            generated_video = video_output.permute(1, 2, 0) + self.promptv_m_c
            generated_text = text_output.permute(1, 2, 0) + self.promptl_m_c
            generated_audio = audio_emb.permute(1, 2, 0) + self.prompta_nm_c
        elif missing_mode == 5:#(T,-A,-V)
            a_query = self.audio_prompt.permute(1, 0, 2)#(64,1,128)
            v_query = self.video_prompt.permute(1, 0, 2)#(64,1,128)
            audio_output = self.cross_modal_transformerA(a_query, text_emb, text_emb)
            video_output = self.cross_modal_transformerV(v_query, text_emb, text_emb)
            #generated_audio = self.audio_decoder(audio_output).permute(1, 2, 0) + self.prompta_m_c
            #generated_video = self.video_decoder(video_output).permute(1, 2, 0) + self.promptv_m_c
            generated_audio = audio_output.permute(1, 2, 0) + self.prompta_m_c
            generated_video = video_output.permute(1, 2, 0) + self.promptv_m_c
            generated_text = text_emb.permute(1, 2, 0) + self.promptl_nm_c
        else:
            generated_audio = audio_emb.permute(1, 2, 0) + self.prompta_nm_c
            generated_video = video_emb.permute(1, 2, 0) + self.promptv_nm_c
            generated_text = text_emb.permute(1, 2, 0) + self.promptl_nm_c
        return generated_text, generated_audio, generated_video
        

    def get_proj_matrix(self):#(7,32,32)
        a_v_l = (
            self.prompta_nm_c @ self.m_a #(d_p,l_a) (l_a,d_p)-->(32,64)(64,32)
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
        )#(7,32,32)

    def forward(self, text, audio, video, missing_mode):
        audio, audio_lengths = audio #(32,375,5)(32,50,5)
        video, video_lengths = video #(32,500,20)(32,50,20)
        text_raw = text #(32,3,50)
        text_bert = self.text_model(text)#[32,50,768]
 
        ###P-1 generative prompt
        text_emb = self.text_proj(text_bert) #(B,50,128)
        s_l = self.text_pool(text_emb) #(B,64,128)(B,L,D)
        audio_emb = self.audio_proj(audio)
        s_a = self.audio_pool(audio_emb)#(B,64,128)
        video_emb = self.video_proj(video)
        s_v = self.video_pool(video_emb)

        #missing_mode = [3 for _ in range(s_l.size(0))]
        missing_mode_2 = 0
        #Ablation Experiments
        text_emb = s_l.permute(1,0,2) #(1,64,128)(B,L,D)-->(L,B,D)
        audio_emb = s_a.permute(1,0,2)  #(1,64,128)-->(64,1,128)
        video_emb = s_v.permute(1,0,2) #(1,64,128)-->(64,1,128)
        text_prompt = self.text_prompt.expand(s_l.size(0), self.tlen, self.prompt_dim)
        audio_prompt = self.audio_prompt.expand(s_l.size(0), self.alen, self.prompt_dim)
        video_prompt = self.video_prompt.expand(s_l.size(0), self.vlen, self.prompt_dim)
        video_lengths = (s_v.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        video_lengths = video_lengths.cpu().to(torch.int64)
        audio_lengths = (s_a.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        if missing_mode_2 == 0:#(-T,A,V)
            text_query = text_prompt.permute(1, 0, 2) # 扩展为 (1, L, D)-->(L,1,D)
            #M1
            # key_value = torch.cat([audio_emb,video_emb], dim=0)
            #text_output = self.cross_modal_transformerT(text_query, key_value, key_value)#(L,1,D)
            # M2--video_1 
            video_1, _  = self.video_model(video_emb.permute(1,0,2), video_lengths)#(32,64,128) -->(32,64,64)|(32,64)
            audio_1, _  = self.audio_model(audio_emb.permute(1,0,2), audio_lengths)
            text_output =  self.a2t(torch.cat([video_1, audio_1], dim=1)).permute(1,0,2) + text_query
            #M4
            #text_output = self.av2t(torch.cat([text_query, key_value], dim=0).permute(1,0,2)).permute(1,0,2)
            #generated_text = self.text_decoder(text_output).permute(1, 2, 0) + self.promptl_m_c#(1,D,L)
            generated_text = text_output.permute(1, 2, 0) #(1,D,L)
            generated_video = video_1 #video_emb.permute(1, 2, 0)  + self.promptv_nm
            generated_audio = audio_1 #audio_emb.permute(1, 2, 0) + self.prompta_nm
        elif missing_mode_2 == 1:#(T,-A,V)
            audio_query = audio_prompt.permute(1, 0, 2)
            key_value = torch.cat([text_emb,video_emb], dim=0)
            audio_output = self.cross_modal_transformerA(audio_query, key_value, key_value)
            #generated_audio = self.audio_decoder(audio_output).permute(1, 2, 0) + self.prompta_m_c
            generated_audio = audio_output.permute(1, 2, 0) + self.prompta_m
            generated_text = text_emb.permute(1, 2, 0) + self.promptl_nm
            generated_video = video_emb.permute(1, 2, 0) + self.promptv_nm
        elif missing_mode_2 == 2:#(T,A,-V)
            video_query = video_prompt.permute(1, 0, 2) #(64,1,128)
            key_value = torch.cat([text_emb,audio_emb], dim=0)#(128,1,128)
            video_output = self.cross_modal_transformerV(video_query, key_value, key_value)#(64,1,128)==query
            # generated_video = self.video_decoder(video_output).permute(1, 2, 0) + self.promptv_m_c
            generated_video = video_output.permute(1, 2, 0) + self.promptv_m
            generated_text = text_emb.permute(1, 2, 0) + self.promptl_nm
            generated_audio = audio_emb.permute(1, 2, 0) + self.prompta_nm
        elif missing_mode_2 == 3:#(-T,-A,V)
            t_query = text_prompt.permute(1, 0, 2)
            a_query = audio_prompt.permute(1, 0, 2)
            #M1-
            # text_output = self.cross_modal_transformerT(t_query, video_emb, video_emb)
            # audio_output = self.cross_modal_transformerA(a_query, video_emb, video_emb)

            # M2--video_1 
            video_1, _  = self.video_model(video_emb.permute(1,0,2), video_lengths)#(32,64,128) -->(32,64,64)|(32,64)
            text_output =  video_1.permute(1,0,2) + t_query
            audio_output = video_1.permute(1,0,2) + a_query

            # M3
            # text_output = t_query + video_emb
            # audio_output =  a_query + video_emb

            # # M4--result is same to M2
            # text_output = self.v2t(torch.cat([t_query, video_emb], dim=0).permute(1,0,2)).permute(1,0,2)
            # audio_output = self.v2a(torch.cat([a_query, video_emb], dim=0).permute(1,0,2)).permute(1,0,2)

            #generated_audio = self.audio_decoder(audio_output).permute(1, 2, 0) + self.prompta_m_c
            #generated_text = self.text_decoder(text_output).permute(1, 2, 0) + self.promptl_m_c
            generated_audio = audio_output.permute(1, 2, 0)
            generated_text = text_output.permute(1, 2, 0)
            generated_video = video_1  #video_emb.permute(1, 2, 0)\video_1 
        elif missing_mode_2 == 4:#(-T,A,-V)
            t_query = text_prompt.permute(1, 0, 2)
            v_query = video_prompt.permute(1, 0, 2)
            # text_output = self.cross_modal_transformerT(t_query, audio_emb, audio_emb)
            # video_output = self.cross_modal_transformerV(v_query, audio_emb, audio_emb)

            # # M2
            # audio_1, _  = self.audio_model(audio_emb.permute(1,0,2), audio_lengths)#(32,64,128) -->(32,64,64)|(32,64)
            # text_output =  audio_1.permute(1,0,2) + t_query
            # video_output = audio_1.permute(1,0,2) + v_query

            # #M4
            text_output = self.a2t(torch.cat([t_query, audio_emb], dim=0).permute(1,0,2)).permute(1,0,2)
            video_output = self.a2v(torch.cat([v_query, audio_emb], dim=0).permute(1,0,2)).permute(1,0,2)

            #generated_video = self.video_decoder(video_output).permute(1, 2, 0) + self.promptv_m_c
            #generated_text = self.text_decoder(text_output).permute(1, 2, 0) + self.promptl_m_c
            generated_video = video_output.permute(1, 2, 0)
            generated_text = text_output.permute(1, 2, 0)
            generated_audio = audio_emb.permute(1, 2, 0) #audio_emb.permute(1, 2, 0)
        elif missing_mode_2 == 5:#(T,-A,-V)
            a_query = audio_prompt.permute(1, 0, 2)#(64,1,128)
            v_query = video_prompt.permute(1, 0, 2)#(64,1,128)
            audio_output = self.cross_modal_transformerA(a_query, text_emb, text_emb)
            video_output = self.cross_modal_transformerV(v_query, text_emb, text_emb)
            #generated_audio = self.audio_decoder(audio_output).permute(1, 2, 0) + self.prompta_m_c
            #generated_video = self.video_decoder(video_output).permute(1, 2, 0) + self.promptv_m_c
            generated_audio = audio_output.permute(1, 2, 0)
            generated_video = video_output.permute(1, 2, 0) 
            generated_text = text_emb.permute(1, 2, 0)
        else:
            generated_audio = audio_emb.permute(1, 2, 0) + self.prompta_nm
            generated_video = video_emb.permute(1, 2, 0) + self.promptv_nm
            generated_text = text_emb.permute(1, 2, 0) + self.promptl_nm

        proj_x_l = generated_audio.permute(0, 2, 1) #(B,D,L)-->(B,L,D)(32,64,128)
        proj_x_a = generated_video.permute(0, 2, 1) #(64,32,128)-->(B,L,D)
        proj_x_v = generated_text.permute(0, 2, 1) #(64,32,128)-->(B,L,D)

        ###Structure 2 --> LSTM +Missing Type Prompt
        text_lengths = (proj_x_l.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        audio_lengths = (proj_x_a.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        video_lengths = (proj_x_v.sum(dim=-1) != 0).sum(dim=1)  # (32,)
        text_lengths =  text_lengths.cpu().to(torch.int64)
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        video_lengths = video_lengths.cpu().to(torch.int64)
        if self.aligned:
            text_early ,t_hidden = self.text_model2(proj_x_l, text_lengths)
            audio_early, a_hidden = self.audio_model(proj_x_a, text_lengths)
            video_early, v_hidden = self.video_model(proj_x_v, text_lengths)
        else:
            text_early, t_hidden  = self.text_model2(proj_x_l, text_lengths)#(32,64,128)-->(32,64,64)|(32,64) 
            audio_early, a_hidden  = self.audio_model(proj_x_a, audio_lengths)#(32,64,128) -->(32,64,64)|(32,64)
            video_early, v_hidden  = self.video_model(proj_x_v, video_lengths)#(32,64,128) --> (32,64,32)|(32,32)

        self.get_proj_matrix()
        batch_prompt = None
        for idx in range(len(text_raw)):
            if batch_prompt is None:#(3,16,32)
                batch_prompt = torch.matmul(
                    self.missing_type_prompt, self.mp[missing_mode[idx]]
                ).unsqueeze(dim=0)#(3,16,32)*(32,32)-->(3,16,32)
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
        batch_prompt = batch_prompt.transpose(0, 1)#(32,3,16,32)-->(3,32,16,32) b=32(3,B,L_P,D)


        ###Structure 3--Transformer
        # (50,B,30) (B,16,30)-->(16,B,30) (l,a,v)(0,1,2)  #(32,768,50)(B,D,L)
        text_early = text_early.permute(1, 0, 2)#(B,L,D)-->(L,B,D) ;;(64,32,32)
        audio_early = audio_early.permute(1, 0, 2)#(32,64,32)-->(L,B,D)
        video_early = video_early.permute(1, 0, 2)#(32,64,32)-->(L,B,D)

        h_l = torch.cat([text_early, batch_prompt[0].transpose(0, 1)], dim=0) #(64+16,32,32)
        h_l = self.trans_l_mem(h_l)#[80,32,30]
        if type(h_l) == tuple:
            h_l = h_l[0]
        last_h_l = last_hl = h_l[-1] #(32,32)
        last_h_l =  torch.cat([last_h_l, t_hidden], dim=-1) #(32,32+32)

        #(50,32,768) (16,32,768)
        h_a = torch.cat([audio_early, batch_prompt[1].transpose(0,1)], dim=0) #(64+16,32,32)
        h_a = self.trans_a_mem(h_a) #(80,32,32)
        if type(h_a) == tuple:
            h_a = h_a[0]
        last_h_a = last_ha = h_a[-1] #(32,32)
        last_h_a =  torch.cat([last_h_a, a_hidden], dim=-1) #(32,32+32)

        h_v = torch.cat([video_early, batch_prompt[2].transpose(0,1)], dim=0) #(64+16,32,32)
        h_v = self.trans_v_mem(h_v) #(80,32,32)
        if type(h_v) == tuple:
            h_v = h_v[0]
        last_h_v = last_hv = h_v[-1] #(32,32)
        last_h_v =  torch.cat([last_h_v, v_hidden], dim=-1) #(32,32+32)

        
        #Structure 4 -- fusion
        fusion_h = torch.cat([last_h_l, last_h_a, last_h_v], dim=-1)#(32,192)
        fusion_h = self.post_fusion_dropout(fusion_h)
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False) #(B,128)
        # text
        text_h = self.post_text_dropout(last_h_l)#last_h_l
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False)
        # audio
        audio_h = self.post_audio_dropout(last_h_a)#last_h_a
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False)
        # vision
        video_h = self.post_video_dropout(last_h_v)#last_h_v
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
        output, final_states = self.rnn(packed_sequence)#[0]:(2,32,128) [1]:(2,32,128)
        output, _ = pad_packed_sequence(output, batch_first=True)  # (B, L, H)(32,64,128)

        h1 = self.dropout(final_states[0].squeeze())
        h2 = self.dropout(output)
        #y_1 = self.linear_1(h1) #(32,30)
        y_1 = self.linear_1(h1[-1]) #two floor(B,D)(32,32)
        y_2 = self.linear_1(h2) #(32,64,32)
        return y_2, y_1
    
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