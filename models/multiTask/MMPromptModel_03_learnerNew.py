# # 做实验：与MMPromptModel_03_learner相比删去自定义AuViSubNet（基于LSTM的视觉特征提取)了视觉编码器,视觉用的是原始特征  ，并且特征长度没有对齐

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import math
from models.subNets.BertTextEncoder import BertTextEncoder
from models.subNets.transformers_encoder.transformer import TransformerEncoder
from transformers import RobertaModel, Data2VecAudioModel, AutoTokenizer
from collections import OrderedDict
from config.paths import pretrained_dir

__all__ = ['MMPromptModel_03_learnerNew']
'''
student model : 去掉Video_model加载mosi-T.pth; 加上Video_model加载mosi-TV.pth
 用于missing rate 0-0.7的实验
'''
class MMPromptModel_03_learnerNew(nn.Module):
    def __init__(self, args):
        super(MMPromptModel_03_learnerNew, self).__init__()
        self.aligned = args.need_data_aligned
        #len-dim mosi(96,299,500) (1024,768,20); mosei(96,299,500) mosei(1024,768,35); sims(64,299,55) (768,768,709);
        # if args.datasetName == 'sims':
        #     # load text pre-trained model
        #     # load audio pre-trained model
        #     self.tlen_original, self.alen_original, self.vlen_original = (64,299,55)
        #     self.text_dim_original, self.audio_dim_original, self.video_dim_original = (768,768,709)
        # if args.datasetName == 'mosei':
        #     self.tlen_original, self.alen_original, self.vlen_original = (96,299,500)
        #     self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,35)
       
        ###mosi
        self.tlen_original, self.alen_original, self.vlen_original = (96,299,500) # args.seq_lens #mosi:(50,375,500) mosei:(50, 375,500)
        self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,20)# args.feature_dims #768,5, 20
        self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 
        self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio

        ###Transformer Encoder Parameter
        self.num_heads = args.num_heads
        self.layers = args.layers #5
        self.attn_dropout = args.attn_dropout
        self.relu_dropout = args.relu_dropout
        self.res_dropout = args.res_dropout
        self.embed_dropout = args.embed_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.attn_mask = args.attn_mask

        ### 0- Text Bert 
        # self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)

        ## 1--Align
        self.tlen, self.alen, self.vlen = 96, 299, 500 #64,64,64
        # text_in, audio_in, video_in = args.feature_dims #768,5, 20
        self.prompt_length = 4 #4/ 16== args.prompt_length
        #args.prompt_dim = 30
        self.prompt_dim = 64 # 64
       
        # # feature filter
        # self.text_filter = ModalFeatureFilter(self.text_dim_original)
        # self.audio_filter = ModalFeatureFilter(self.audio_dim_original)
        # self.vedio_filter = ModalFeatureFilter(self.video_dim_original)
        
        self.text_dim_mlp = MLPLayer(self.text_dim_original, self.prompt_dim)
        self.audio_dim_mlp = MLPLayer(self.audio_dim_original, self.prompt_dim)
        self.video_dim_mlp = MLPLayer(self.video_dim_original, self.prompt_dim)
    
       
        #P-1 Generative Prompt cross attention生成提示与跨注意力组件
        #layer_norm_eps=1e-5
        d_model = 64
        self.ln = nn.LayerNorm(d_model, eps=1e-5)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn_l = FFN(d_model, d_model)
        self.ffn_a = FFN(d_model, d_model)
        self.ffn_v = FFN(d_model, d_model)

        ## Prompt for missing modalities zeros randn  生成提示（模态缺失生成的核心，可训练向量）
        self.prompt_learner_T = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))
        self.prompt_learner_V = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))
        self.prompt_learner_A = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))

        ### 3种 
        self.v2a = MLPLayer(self.prompt_dim, self.prompt_dim)
        self.v2l = MLPLayer(self.prompt_dim, self.prompt_dim)
        
        self.inversion_t = MLPLayer(
            self.prompt_length + self.alen + self.vlen, self.tlen, True
        )
        self.inversion_a = MLPLayer(
            self.prompt_length + self.tlen + self.vlen, self.alen, True
        )
        self.inversion_v = MLPLayer(
           self.prompt_length + self.tlen + self.alen, self.vlen, True
        )
        self.inversion_a2l = MLPLayer(
            self.prompt_length + self.alen, self.tlen, True
        )
        self.inversion_a2v = MLPLayer(
            self.prompt_length + self.alen, self.vlen, True
        )
        self.inversion_v21 = MLPLayer(
            self.prompt_length + self.vlen, self.tlen, True
        )
        self.inversion_v2a = MLPLayer(
           self.prompt_length + self.vlen , self.alen, True
        )
        self.inversion_l2a = MLPLayer(
            self.prompt_length + self.tlen, self.alen, True
        )
        self.inversion_l2v = MLPLayer(
           self.prompt_length + self.tlen , self.vlen, True
        )
        ##3种 去掉prompt
        # self.inversion_t = MLPLayer(
        #     self.alen + self.vlen, self.tlen, True
        # )
        # self.inversion_a = MLPLayer(
        #     self.tlen + self.vlen, self.alen, True
        # )
        # self.inversion_v = MLPLayer(
        #     self.tlen + self.alen, self.vlen, True
        # )
        #  self.inversion_a2l = MLPLayer(
        #     self.alen, self.tlen, True
        # )
        # self.inversion_a2v = MLPLayer(
        #     self.alen, self.vlen, True
        # )
        # self.inversion_v21 = MLPLayer(
        #     self.vlen, self.tlen, True
        # )
        # self.inversion_v2a = MLPLayer(
        #     self.vlen , self.alen, True
        # )
        # self.inversion_l2a = MLPLayer(
        #     self.tlen, self.alen, True
        # )
        # self.inversion_l2v = MLPLayer(
        #     self.tlen , self.vlen, True
        # )
       
        # Genarative Transformer
        self.cross_modal_attn_l = self.get_network(self_type="cross_model_atten") # l:K; generative modality
        self.cross_modal_attn_a = self.get_network(self_type="cross_model_atten") # a:K; generative modality
        self.cross_modal_attn_v = self.get_network(self_type="cross_model_atten") # v:K; generative modality

        ## 2. Crossmodal Attentions
        self.trans_l_with_a = self.get_network(self_type="la")
        self.trans_l_with_v = self.get_network(self_type="lv")

        self.trans_a_with_l = self.get_network(self_type="al")
        self.trans_a_with_v = self.get_network(self_type="av")

        self.trans_v_with_l = self.get_network(self_type="vl")
        self.trans_v_with_a = self.get_network(self_type="va")

        # 3. Self Attentions (Could be replaced by LSTMs, GRUs, etc.)
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3)
        
        # 4-fusion
        # the post_fusion layers
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)#(768+32+16 --> 128) (32+32+32-->128)
        self.post_fusion_layer_1 = nn.Linear(self.prompt_dim*9, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(self.prompt_dim*3, args.post_text_dim) # (64-->64)
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim) # 64 --> 64
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(self.prompt_dim*3, args.post_audio_dim)# (64-->16)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 16-->16
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(self.prompt_dim*3, args.post_video_dim) # (64-->32)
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
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout
        elif self_type == "a_mem":
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout
        elif self_type == "v_mem":
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout
        elif self_type == "cross_prompt_t":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "cross_prompt_a":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "cross_prompt_v":
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type == "cross_model_atten":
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
    def add_gaussian_noise(self, x):
        # 计算 mu 和 sigma
        mu = x.mean(dim=(1), keepdim=True)    # (B, 1, D)
        sigma = x.std(dim=(1), keepdim=True)  # (B, 1, D)
        gaussian_noise = x * sigma + mu  # 直接广播运算
        return gaussian_noise

    def generate_complete_data(self, x_l, x_a, x_v, missing_mode): #(L,D)
        x_l, x_a, x_v = x_l.unsqueeze(dim=0), x_a.unsqueeze(dim=0), x_v.unsqueeze(dim=0)#(1,L,D) (1,L,D) (1,L,D)
        x_l_noise = self.add_gaussian_noise(x_l).permute(1,0,2)
        x_a_noise = self.add_gaussian_noise(x_a).permute(1,0,2)
        x_v_noise = self.add_gaussian_noise(x_v).permute(1,0,2)
        Z_L = x_l.permute(1,0,2) #(1,64,128)(B,L,D)-->(L,B,D)
        Z_A = x_a.permute(1,0,2)  #(1,64,128)-->(64,1,128)
        Z_V = x_v.permute(1,0,2) #(1,64,128)-->(64,1,128)

        #Generate
        if missing_mode == 0:#(-T,A,V)
    
            ### Inversion t
            P_L = torch.cat([self.prompt_learner_T, Z_A, Z_V], dim=0) # (L,B,D) -> (2L+PL,B,D)
            Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) #(L,B,D)
            
            ### Inversion t, 无prompt
            # P_L = torch.cat([Z_A, Z_V], dim=0) # (L,B,D) -> (2L+PL,B,2)
            # Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) #(L,B,D)
           
            # generated_text = Z_Lh 
            # generated_audio = Z_A 
            # generated_video = Z_V 
            generated_text = Z_L 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 
        elif missing_mode == 1:#(T,-A,V)
           
            ### Iinversion A:
            P_A = torch.cat([self.prompt_learner_A , Z_L, Z_V], dim=0) # (L,B,D)
            Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 
            
            # P_A = torch.cat([Z_L, Z_V], dim=0) # (L,B,D)
            # Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 

         
            # generated_audio = Z_Ah 
            # generated_text = Z_L 
            # generated_video = Z_V 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A 
            generated_video = Z_V + x_v_noise 
        elif missing_mode == 2:#(T,A,-V)
            # Z_V = video_query = self.video_prompt #(64,1,128)
            
            ### Inversion V:
            P_V = torch.cat([self.prompt_learner_V, Z_L, Z_A], dim=0) # (L,B,D)
            Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # P_V = torch.cat([Z_L, Z_A], dim=0) # (L,B,D)
            # Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # generated_video = Z_Vh 
            # generated_text = Z_L 
            # generated_audio = Z_A 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A +  x_a_noise
            generated_video =  Z_V 
        elif missing_mode == 3:#(-T,-A,V)
            # Z_L = t_query = self.text_prompt 
            # Z_A = a_query = self.audio_prompt
            
            # # Inversion
            # P_L = torch.cat([self.prompt_learner_T, Z_V], dim=0) # (L,B,D)
            # Z_L = self.inversion_v21(P_L.transpose(0, 1)).transpose(0, 1) 
            # P_A = torch.cat([self.prompt_learner_A, Z_V], dim=0) # (L,B,D)
            # Z_A = self.inversion_v2a(P_A.transpose(0, 1)).transpose(0, 1) 
            
            Z_V2L = self.v2l(Z_V.transpose(1, 2)) #(L,D,B)
            Z_V2A = self.v2a(Z_V.transpose(1, 2)) #(L,D,B)
            P_L = torch.cat([self.prompt_learner_T, Z_V2L.permute(0,2,1)], dim=0) # (L,B,D)
            Z_L = self.inversion_v21(P_L.transpose(0, 1)).transpose(0, 1) 
            P_A = torch.cat([self.prompt_learner_A, Z_V2A.transpose(1, 2)], dim=0) # (L,B,D)
            Z_A = self.inversion_v2a(P_A.transpose(0, 1)).transpose(0, 1) 
            
            # P_L = torch.cat([ Z_V, Z_V], dim=0) # (L,B,D)
            # Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) 
            # P_A = torch.cat([ Z_V, Z_V], dim=0) # (L,B,D)
            # Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 
            

            # generated_text = Z_Lh 
            # generated_audio = Z_Ah 
            # generated_video = Z_V 
            generated_text = Z_L
            generated_audio = Z_A 
            generated_video = Z_V 

        elif missing_mode == 4:#(-T,A,-V)
            # Z_L = t_query = self.text_prompt 
            # Z_V = v_query = self.video_prompt 
            
            # Inversion
            P_L = torch.cat([self.prompt_learner_T, Z_A], dim=0) # (L,B,D)
            Z_L = self.inversion_a2l(P_L.transpose(0, 1)).transpose(0, 1) 
            P_V = torch.cat([self.prompt_learner_V, Z_A], dim=0) # (L,B,D)
            Z_V = self.inversion_a2v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # P_L = torch.cat([ Z_A, Z_A], dim=0) # (L,B,D)
            # Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) 
            # P_V = torch.cat([ Z_A, Z_A], dim=0) # (L,B,D)
            # Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1) 
    
            # generated_video = Z_Vh 
            # generated_text = Z_Lh 
            # generated_audio = Z_A
            generated_text = Z_L
            generated_audio =  Z_A + x_a_noise 
            generated_video = Z_V
        elif missing_mode == 5:#(T,-A,-V)
            # Z_A = a_query = self.audio_prompt #(64,1,128)
            # Z_V = v_query = self.video_prompt  #(64,1,128)
            
            # Inversion
            P_A = torch.cat([self.prompt_learner_A, Z_L], dim=0) # (L,B,D)
            Z_A = self.inversion_l2a(P_A.transpose(0, 1)).transpose(0, 1) 
            P_V = torch.cat([self.prompt_learner_V, Z_L], dim=0) # (L,B,D)
            Z_V = self.inversion_l2v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # P_A = torch.cat([ Z_L, Z_L], dim=0) # (L,B,D)
            # Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 
            # P_V = torch.cat([ Z_L, Z_L], dim=0) # (L,B,D)
            # Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1)
    
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A
            generated_video = Z_V
        else:
            # generated_audio = Z_A 
            # generated_video = Z_V 
            # generated_text =  Z_L 
            generated_text = Z_L + x_l_noise 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 
        return generated_text, generated_audio, generated_video


    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, 
                 vision_feature, vision_mask, missing_mode):
        # audio, audio_lengths = audio #(32,375,5)
        # video, video_lengths = video #(32,500,20)
        text_raw = text_inputs #(32,3,50)
        # text_bert = self.text_model(text)#[32,50,768]

        #Text
        raw_output = self.text_model(text_inputs, text_mask, return_dict=True)        
        T_last_hidden_state = raw_output["last_hidden_state"] # [b,96,1024]
        text_bert =  T_last_hidden_state 

        #Audio 
        audio_out = self.data2vec_model(audio_inputs, audio_mask, output_attentions=True)
        A_hidden_states = audio_out.last_hidden_state  # [b,299,768]
        audio = A_hidden_states
       
        #Vision # 原始的视觉特征，没有进行lstm编码器处理
        video = vision_feature # [b,500,20]
 
        ###Structure 0--Enhance and Align
        # text_bert = self.text_filter(text_bert)
        # audio = self.audio_filter(audio)
        # video  = self.vedio_filter(video)
         
        #特征维度对齐，但是长度没有对齐
        s_l = self.text_dim_mlp(text_bert.transpose(1,2)).transpose(1, 2) #(B,L,D)(32,96,64)
        s_a = self.audio_dim_mlp(audio.transpose(1,2)).transpose(1,2) #(B,L,D)(32,299,64)
        s_v = self.video_dim_mlp(video.transpose(1,2)).transpose(1,2) # (B,L,D) (32,500,64)

        
        ###Structure 1 -- Missing Modality Generative Module
        Z_L =  s_l #(B,L,D)(32,96,64)
        Z_A =  s_a
        Z_V =  s_v

        missing_mode = [3 for _ in range(s_l.size(0))]#[3 for _ in range(s_l.size(0))] 这段代码创建了一个长度为 B 的列表，列表中的每个元素都是 3
        #即只有视觉模态
        ss_l, ss_a, ss_v = None, None, None
        for idx in range(len(text_raw)):# 逐样本生成缺失模态特征（处理批次内不同样本的不同缺失模式）
            s_l_temp, s_a_temp, s_v_temp = self.generate_complete_data(
                Z_L[idx], Z_A[idx], Z_V[idx], missing_mode[idx])
            if ss_l is None:
                ss_l = s_l_temp
                ss_a = s_a_temp
                ss_v = s_v_temp
            else:
                ss_l = torch.cat([ss_l, s_l_temp], dim=1) # (L,B,D)(32,128,64)
                ss_a = torch.cat([ss_a, s_a_temp], dim=1) #(64,32,128)
                ss_v = torch.cat([ss_v, s_v_temp], dim=1) #(64,32,128)
      
        # Z_Lh = ss_l
        # Z_Ah = ss_a
        # Z_Vh = ss_v
        
        ###Structure 2 -- Muti-level Modality Interaction         MCIM
        Z_LAV = torch.cat([ss_l, ss_a, ss_v], dim=0)
        Z_LA = torch.cat([ss_l, ss_a], dim=0)
        Z_LV = torch.cat([ss_l, ss_v], dim=0)
        Z_LC = self.ln(self.cross_modal_attn_l(ss_l, Z_LAV, Z_LAV) +ss_l)#(t,s,s)
        Z_Lf = self.ln(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
        Z_Lh = self.ln2(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)
        
        Z_ALV = torch.cat([ss_a, ss_l, ss_v], dim=0) #(L,B,D)
        Z_AL = torch.cat([ss_a, ss_l], dim=0)
        Z_AV = torch.cat([ss_a, ss_v], dim=0)
        Z_AC = self.ln(self.cross_modal_attn_a(ss_a, Z_ALV, Z_ALV) + ss_a)#(t,s,s)
        Z_Af = self.ln(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
        Z_Ah = self.ln2(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
        
        Z_VLA = torch.cat([ss_v, ss_l, ss_a], dim=0)
        Z_VL = torch.cat([ss_v, ss_l], dim=0)
        Z_VA = torch.cat([ss_v, ss_a], dim=0)
        Z_VC = self.ln(self.cross_modal_attn_v(ss_v, Z_VLA, Z_VLA) + ss_v)#(t,s,s)
        Z_Vf = self.ln(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
        Z_Vh = self.ln2(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)

        ###Structure 3 -- Hybrid-Attention Transformer        MulT
        h_l_with_as = self.trans_l_with_a(Z_Lh, Z_Ah, Z_Ah)#(50,32,30)(L,B,D)
        h_l_with_vs = self.trans_l_with_v(Z_Lh, Z_Vh, Z_Vh)#(50,32,30)(L,B,D)
        h_ls = torch.cat([h_l_with_as, h_l_with_vs, Z_Lh], dim=2)#(50,32,60)(L,B,2D)
        h_ls = self.trans_l_mem(h_ls)#(50,32,60)
        if type(h_ls) == tuple:
            h_ls = h_ls[0]
        last_h_l = last_hs = h_ls[-1] #(32,60) (B,2*D)

        h_a_with_ls = self.trans_a_with_l(Z_Ah, Z_Lh, Z_Lh)
        h_a_with_vs = self.trans_a_with_v(Z_Ah, Z_Vh, Z_Vh)
        h_as = torch.cat([h_a_with_ls, h_a_with_vs, Z_Ah], dim=2)
        h_as = self.trans_a_mem(h_as)#(50,32,60)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = last_hs = h_as[-1]#(32,60)

        h_v_with_ls = self.trans_v_with_l(Z_Vh, Z_Lh, Z_Lh)
        h_v_with_as = self.trans_v_with_a(Z_Vh, Z_Ah, Z_Ah)
        h_vs = torch.cat([h_v_with_ls, h_v_with_as, Z_Vh], dim=2)
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = last_hs = h_vs[-1]#(32,60)

    
        #Structure 4 -- fusion  多模态融合与单模态预测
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
        output, final_states = self.rnn(packed_sequence)#[0]:(1,32,32) [1]:(1,32,32)
        padded_output, _ = pad_packed_sequence(output, batch_first=True)  # shape: (batch_size, seq_len, hidden_size)
    
        h = self.dropout(final_states[0].squeeze())
        y_1 = self.linear_1(h)
        y_2 = self.linear_1(padded_output) #(32,80,30)
        return   y_2 ,y_1
    
class FFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(0.1)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(0.1)
    def forward(self, x):
        x = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.dropout2(x)

class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.encoding = torch.zeros(max_len, d_model)
        positions = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        self.encoding[:, 0::2] = torch.sin(positions * div_term)
        self.encoding[:, 1::2] = torch.cos(positions * div_term)
        self.encoding = self.encoding.unsqueeze(0)
        # self.encoding = self.encoding.cuda()
        
    def forward(self, x):
        encoding = self.encoding.to(x.device)
        return x + encoding[:, :x.size(1)]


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
    
class ModalFeatureFilter(nn.Module):
    def __init__(self, feature_dim):
        """
        MFF 模态特征过滤器，用于选择最有用的信息并去除低层次噪声特征。
        :param feature_dim: 模态特征维度
        """
        super(ModalFeatureFilter, self).__init__()
        
        # 线性变换参数
        self.W_l = nn.Linear(feature_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)  

    def forward(self, H_v):#(B,L,D)
        # 计算 gating 信号的 logits (θ_v)
        avg_pooled = torch.mean(H_v, dim=1)  # (batch_size, feature_dim)
        theta_v = F.leaky_relu(self.W_l(avg_pooled))  # (batch_size, feature_dim)
    
        # 计算 gating 概率 z_v
        z_v = torch.sigmoid(self.norm(theta_v)).unsqueeze(1) # (batch_size, 1, feature_dim)
        
        # 计算最终的 gating 视觉特征 V_gate
        V_gate = z_v * H_v  # (batch_size, seq_len, feature_dim)
        
        return V_gate
