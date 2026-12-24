import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import math
from models.subNets.transformers_encoder.transformer import TransformerEncoder 
from transformers import RobertaModel, Data2VecAudioModel, AutoTokenizer
from collections import OrderedDict
from config.paths import pretrained_dir

__all__ = ['ModelAV_03_learner']  #__all__ 是一个特殊的变量，用于定义一个模块或包中可以被 from module import * 导入的名称列表。

# __all__ 是一个字符串列表，用于明确指定可以被 from module import * 导入的名称。如果你在模块中定义了 __all__，那么只有在这个列表中的名称会被导入，其他的对象（比如变量、类、函数等）则会被忽略。
# 如果没有定义 __all__，from module import * 会默认导入模块中定义的所有对象（通常是那些没有以下划线 _ 开头的名字）。
'''
student model : 加上Video_model加载mosi.pth, 用于模态消融的实验

'''
class ModelAV_03_learner(nn.Module):
    def __init__(self, args):
        super(ModelAV_03_learner, self).__init__()
        self.aligned = args.need_data_aligned
        ### mosi
        self.tlen_original, self.alen_original, self.vlen_original = (96,299,500) # args.seq_lens #mosi:(50,375,500) mosei:(50, 375,500)
        self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,20)# args.feature_dims #768,5, 20
        
        #模型输入的特征提取，具体来说是加载文本、音频和视觉数据的 编码器 部分
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_dir('roberta-large')) #将原始文本（如句子）转换成模型可以理解的 token IDs 和对应的 attention mask 等信息。
        self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 处理输入的 tokens，并输出相应的上下文表示（embedding），通常用于进一步的任务（
        self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio
        self.video_model = AuViSubNet(self.video_dim_original, 64, 64, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout) #64 #args.v_lstm_hidden_size
        
        
        ## 1--Align-模态对齐配置（统一三模态时序长度与特征维度，适配提示学习）
        self.tlen, self.alen, self.vlen = 64, 64, 64 #64,64,64
        # text_in, audio_in, video_in = args.feature_dims #768,5, 20
        self.prompt_length = 16 #4/ 16== args.prompt_length
        #args.prompt_dim = 30
        self.prompt_dim = 64 # 64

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

        ## 1--Align（统一三模态时序长度与特征维度，适配提示学习）
        self.text_dim_mlp = MLPLayer(self.text_dim_original, self.prompt_dim)
        self.audio_dim_mlp = MLPLayer(self.audio_dim_original, self.prompt_dim)
        
        self.video_dim_mlp = MLPLayer(64, self.prompt_dim)
        self.text_len_mlp = MLPLayer(self.tlen_original, self.tlen)
        self.audio_len_mlp = MLPLayer(self.alen_original, self.alen)
        self.video_len_mlp = MLPLayer(self.vlen_original, self.vlen)

        # # feature filter
        # self.text_filter = ModalFeatureFilter(self.text_dim_original)
        # self.audio_filter = ModalFeatureFilter(self.audio_dim_original)
        # self.vedio_filter = ModalFeatureFilter(64) #self.video_dim_original



       
        #P-1 Generative Prompt cross attention
        #layer_norm_eps=1e-5
        d_model = 64 #64
        self.posi_encoding_l = PositionalEncoding(d_model)
        self.posi_encoding_a = PositionalEncoding(d_model)
        self.posi_encoding_v = PositionalEncoding(d_model)
        self.ln_l1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_l2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_a1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_a2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_v1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_v2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln = nn.LayerNorm(d_model, eps=1e-5)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn_l = FFN(d_model, d_model)
        self.ffn_a = FFN(d_model, d_model)
        self.ffn_v = FFN(d_model, d_model)
        
        # Genarative Transformer
        self.cross_modal_attn_l = self.get_network(self_type="cross_model_atten") # l:K; generative modality
        self.cross_modal_attn_a = self.get_network(self_type="cross_model_atten") # a:K; generative modality
        self.cross_modal_attn_v = self.get_network(self_type="cross_model_atten") # v:K; generative modality

        ###P-2 MLP
        self.prompt_learner_T = PromptLearner(self.tokenizer, self.text_model, True) # model 使用自然语言的语义知识初始化，提供语义上有意义的 prompt 起点
        self.prompt_learner_V = nn.Parameter(torch.zeros(1, 4, self.prompt_dim))#直接定义的可学习参数张量，形状为 [1, 4, prompt_dim]# 视觉前缀提示
        self.prompt_learner_A = nn.Parameter(torch.zeros(1, 4, self.prompt_dim))## 音频前缀提示
        #固定 4 个 token 长度的 “前缀提示”，用于拼接在生成特征前（如视觉缺失时，前缀提示 + 文本 / 音频特征生成视觉）；
        self.text_prompt = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))#modality_length, embed_dim#生成提示
        self.audio_prompt = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))
        self.video_prompt = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))


        #输出长度=目标模态长度-提示前缀长度（64-4=60）
        self.avp_t = MLPLayer(
            self.alen + self.vlen, self.tlen - 4 , True
        )
        self.tvp_a = MLPLayer(
            self.tlen + self.vlen, self.alen - 4, True
        )
        self.tap_v = MLPLayer(
            self.tlen + self.alen, self.vlen - 4, True
        )

        self.vp_t = MLPLayer(
            self.vlen, self.tlen - 4, True
        )
        self.vp_a = MLPLayer(
            self.vlen, self.alen - 4, True
        )
        self.ap_t = MLPLayer(#64,60
            self.alen, self.tlen - 4, True
        )
        self.ap_v = MLPLayer(
            self.alen, self.vlen - 4, True
        )
        self.tp_a = MLPLayer(
            self.tlen, self.alen - 4, True
        )
        self.tp_v = MLPLayer(
           self.tlen, self.vlen - 4, True
        )
        # self.v_t = MLPLayer(
        #     self.vlen, self.tlen, True
        # )
        # self.v_a = MLPLayer(
        #    self.vlen, self.alen, True
        # )
        # self.a_t = MLPLayer(
        #    self.alen, self.tlen, True
        # )
        # self.a_v = MLPLayer(
        #   self.alen, self.vlen, True
        # )
        # self.t_a = MLPLayer(
        #    self.tlen, self.alen, True
        # )
        # self.t_v = MLPLayer(
        #     self.tlen, self.vlen, True
        # )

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
        # self.post_fusion_layer_1 = nn.Linear(90, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(self.prompt_dim*3, args.post_text_dim) # (64-->64)
        #self.post_text_layer_1 = nn.Linear(30, args.post_text_dim) 
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim) # 64 --> 64
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(self.prompt_dim*3, args.post_audio_dim)# (64-->16)
        #self.post_audio_layer_1 = nn.Linear(30, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 16-->16
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(self.prompt_dim*3, args.post_video_dim) # (64-->32)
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
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout
        elif self_type == "a_mem":
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout_a
        elif self_type == "v_mem":
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout_v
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
    
    def add_gaussian_noise_1(self, tensor, mean=0, std=1):
        noise = torch.randn(tensor.size()) * std + mean
        noisy_tensor = tensor + noise.to(tensor.device)
        return noisy_tensor

    #缺失模态直接使用对应的生成提示补位，采用 MCIM模块交互生成对应的缺失模态
    def generate_complete_data(self, x_l, x_a, x_v, missing_mode):
        x_l, x_a, x_v = x_l.unsqueeze(dim=0), x_a.unsqueeze(dim=0), x_v.unsqueeze(dim=0)#(1,L,D) (1,L,D) (1,L,D)
        x_l_noise = self.add_gaussian_noise(x_l).permute(1,0,2)
        x_a_noise = self.add_gaussian_noise(x_a).permute(1,0,2)
        x_v_noise = self.add_gaussian_noise(x_v).permute(1,0,2)
        Z_L = x_l.permute(1,0,2) #(1,64,128)(B,L,D)-->(L,B,D)
        Z_A = x_a.permute(1,0,2)  #(1,64,128)-->(64,1,128)
        Z_V = x_v.permute(1,0,2) #(1,64,128)-->(64,1,128)

        #Generate
        if missing_mode == 0:#(-T,A,V)
            Z_L = text_query = self.text_prompt # 扩展为 (1, L, D)-->(L,1,D)
            Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)
            Z_LA = torch.cat([Z_L, Z_A], dim=0)
            Z_LV = torch.cat([Z_L, Z_V], dim=0)
            Z_LC = self.ln(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
            Z_Lf = self.ln(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
            Z_Lh = self.ln2(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)
            # generated_text = Z_Lh 
            # generated_audio = Z_A 
            # generated_video = Z_V 
            generated_text = Z_Lh  # self.promptl_m.unsqueeze(dim=1) 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 
        elif missing_mode == 1:#(T,-A,V)
            Z_A = audio_query = self.audio_prompt
            Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0) #(L,B,D)
            Z_AL = torch.cat([Z_A, Z_L], dim=0)
            Z_AV = torch.cat([Z_A, Z_V], dim=0)
            Z_AC = self.ln(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
            Z_Af = self.ln(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
            Z_Ah = self.ln2(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
            # generated_audio = Z_Ah 
            # generated_text = Z_L 
            # generated_video = Z_V 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_Ah 
            generated_video = Z_V + x_v_noise 
        elif missing_mode == 2:#(T,A,-V)
            Z_V = video_query = self.video_prompt #(64,1,128)
            Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
            Z_VL = torch.cat([Z_V, Z_L], dim=0)
            Z_VA = torch.cat([Z_V, Z_A], dim=0)
            Z_VC = self.ln(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
            Z_Vf = self.ln(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
            Z_Vh = self.ln2(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
            # generated_video = Z_Vh 
            # generated_text = Z_L 
            # generated_audio = Z_A 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A +  x_a_noise
            generated_video =  Z_Vh 
        elif missing_mode == 3:#(-T,-A,V)
            Z_L = t_query = self.text_prompt 
            Z_A = a_query = self.audio_prompt 

            Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)
            Z_LA = torch.cat([Z_L, Z_A], dim=0)
            Z_LV = torch.cat([Z_L, Z_V], dim=0)
            Z_LC = self.ln(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
            Z_Lf = self.ln(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
            Z_Lh = self.ln2(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)

            Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0)
            Z_AL = torch.cat([Z_A, Z_L], dim=0)
            Z_AV = torch.cat([Z_A, Z_V], dim=0)
            Z_AC = self.ln(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
            Z_Af = self.ln(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
            Z_Ah = self.ln2(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)

            # generated_text = Z_Lh 
            # generated_audio = Z_Ah 
            # generated_video = Z_V 
            generated_text = Z_Lh 
            generated_audio = Z_Ah 
            generated_video = Z_V + x_v_noise 

        elif missing_mode == 4:#(-T,A,-V)
            Z_L = t_query = self.text_prompt 
            Z_V = v_query = self.video_prompt 

            Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)
            Z_LA = torch.cat([Z_L, Z_A], dim=0)
            Z_LV = torch.cat([Z_L, Z_V], dim=0)
            Z_LC = self.ln(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
            Z_Lf = self.ln(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
            Z_Lh = self.ln2(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)

            Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
            Z_VL = torch.cat([Z_V, Z_L], dim=0)
            Z_VA = torch.cat([Z_V, Z_A], dim=0)
            Z_VC = self.ln(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
            Z_Vf = self.ln(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
            Z_Vh = self.ln2(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
 
            # generated_video = Z_Vh 
            # generated_text = Z_Lh 
            # generated_audio = Z_A
            generated_text = Z_Lh 
            generated_audio =  Z_A + x_a_noise 
            generated_video = Z_Vh 
        elif missing_mode == 5:#(T,-A,-V)
            Z_A = a_query = self.audio_prompt #(64,1,128)
            Z_V = v_query = self.video_prompt  #(64,1,128)

            Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0)
            Z_AL = torch.cat([Z_A, Z_L], dim=0)
            Z_AV = torch.cat([Z_A, Z_V], dim=0)
            Z_AC = self.ln(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
            Z_Af = self.ln(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
            Z_Ah = self.ln2(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)

            Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
            Z_VL = torch.cat([Z_V, Z_L], dim=0)
            Z_VA = torch.cat([Z_V, Z_A], dim=0)
            Z_VC = self.ln(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
            Z_Vf = self.ln(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
            Z_Vh = self.ln2(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)

            # generated_audio = Z_Ah 
            # generated_video = Z_Vh
            # generated_text = Z_L 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_Ah 
            generated_video = Z_Vh 
        else:
            # generated_audio = Z_A 
            # generated_video = Z_V 
            # generated_text =  Z_L 
            generated_text = Z_L + x_l_noise 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 
        return generated_text, generated_audio, generated_video


    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask,  vision_feature, vision_mask, missing_mode):
        # audio, audio_lengths = audio #(32,375,5)
        # video, video_lengths = video #(32,500,20)
        # text_raw = text #(32,3,50)
        # text_bert = self.text_model(text)#[32,50,768]

        #Text
        raw_output = self.text_model(text_inputs, text_mask, return_dict=True)        
        T_last_hidden_state = raw_output["last_hidden_state"] # [b,96,1024]
        text_bert =  T_last_hidden_state
        b = text_bert.size(0)
        prefixT = self.prompt_learner_T(b).permute(1,0,2) #  T prompt prefix #(B,4,64)

        #Audio 
        audio_out = self.data2vec_model(audio_inputs, audio_mask, output_attentions=True)
        A_hidden_states = audio_out.last_hidden_state  # [b,299,768]
        audio = A_hidden_states
        prefixA = self.prompt_learner_A.expand(b, -1, -1).permute(1,0,2) #(B,4,64)

        #Vision vision_feature :[b,500,20]
        # video_lengths = (vision_feature.sum(dim=-1) != 0).sum(dim=1)  # (b,)
        video_lengths = torch.full((vision_feature.size(0),), 500)  # (b,)
        video_lengths = video_lengths.cpu().to(torch.int64)
        video, v_hidden  = self.video_model(vision_feature, video_lengths)#(b,500,64) --> (b,500,64)|(b,64)
        prefixV = self.prompt_learner_V.expand(b, -1, -1).permute(1,0,2)
 

 
        ###1--Align

        #1-1 enhance feature
        # text_bert = self.text_filter(text_bert)
        # audio = self.audio_filter(audio)
        # video  = self.vedio_filter(video)



        text_emb = self.text_dim_mlp(text_bert.transpose(1,2)).transpose(1, 2) #(B,L,D)(32,50,64)
        s_l =  self.text_len_mlp(text_emb) #(B,L,D)
        audio_emb = self.audio_dim_mlp(audio.transpose(1,2)).transpose(1,2)
        s_a =  self.audio_len_mlp(audio_emb) #(B,L,D) (B,64,64)
        video_emb = self.video_dim_mlp(video.transpose(1,2)).transpose(1,2)
        s_v =  self.video_len_mlp(video_emb) #(B,L,D)

        proj_x_l = self.posi_encoding_l(s_l) #(B,L,D)(32,64,64)
        proj_x_a = self.posi_encoding_a(s_a)
        proj_x_v = self.posi_encoding_v(s_v) 
        
        ###Structure 2 -- Multi-grained Crossmodal Interaction Module
        Z_L = proj_x_l #(B,L,D)(32,64,64)
        Z_A = proj_x_a 
        Z_V = proj_x_v 
         
        x_l_noise = self.add_gaussian_noise(Z_L).permute(1,0,2)
        x_a_noise = self.add_gaussian_noise(Z_A).permute(1,0,2)
        #x_v_noise = self.add_gaussian_noise(Z_A).permute(1,0,2)###关键
        x_v_noise = self.add_gaussian_noise(Z_V).permute(1,0,2)
        
        Z_L = Z_L.permute(1,0,2) #(1,64,128)(B,L,D)-->(L,B,D)
        Z_A = Z_A.permute(1,0,2)  #(1,64,128)-->(64,1,128)
        Z_V = Z_V.permute(1,0,2) #(1,64,128)-->(64,1,128)
                                                                          #(self.prompt_length, 1, self.prompt_dim)(16,1,64)-->(16,B,64)
        text_prompt_exp = self.text_prompt.expand(-1, Z_L.size(1), -1)   # (L, B, D)  #Z_L.size(1)是Z_L的第二维大小，维度为 -1 的地方表示 不变。
        audio_prompt_exp = self.audio_prompt.expand(-1, Z_L.size(1), -1) 
        video_prompt_exp = self.video_prompt.expand(-1, Z_L.size(1), -1) 

        missing_mode = 3

            #Generate
        if missing_mode == 0:#(-T,A,V)
            # Z_L = text_query  # (L,B,D)
            
            Z_L = torch.cat([text_prompt_exp, Z_A, Z_V], dim=0) # (L,B,D)
            Z_L = self.avp_t(Z_L.transpose(0, 1)).transpose(0, 1) 

            # Z_L = torch.cat([Z_A, Z_V], dim=0) # (L,B,D)
            # Z_L = self.av_t(Z_L.transpose(0, 1)).transpose(0, 1) 

            Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)
            Z_LA = torch.cat([Z_L, Z_A], dim=0)
            Z_LV = torch.cat([Z_L, Z_V], dim=0)
            Z_LC = self.ln_l1(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
            Z_Lf = self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
            Z_Lh = self.ln_l1(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)
            # generated_text = Z_Lh 
            # generated_audio = Z_A 
            # generated_video = Z_V 
            generated_text = Z_Lh  # self.promptl_m.unsqueeze(dim=1) 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 
        
        elif missing_mode == 1:#(T,-A,V)
            # Z_A = audio_query = self.audio_prompt
            
            Z_A = torch.cat([video_prompt_exp, Z_L, Z_V], dim=0) # (L,B,D)
            Z_A = self.tvp_a(Z_A.transpose(0, 1)).transpose(0, 1) 
                  
            # Z_A = torch.cat([Z_L, Z_V], dim=2) # (L,B,D)
            # Z_A = self.tv_a(Z_A.transpose(1, 2)).transpose(1, 2) 

            Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0) #(L,B,D)
            Z_AL = torch.cat([Z_A, Z_L], dim=0)
            Z_AV = torch.cat([Z_A, Z_V], dim=0)
            Z_AC = self.ln_a1(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
            Z_Af = self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
            Z_Ah = self.ln_a1(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
            # generated_audio = Z_Ah 
            # generated_text = Z_L 
            # generated_video = Z_V 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_Ah 
            generated_video = Z_V + x_v_noise 
        
        elif missing_mode == 2:#(T,A,-V)
            # Z_V = video_query = self.video_prompt #(64,1,128)
            
            Z_V = torch.cat([video_prompt_exp, Z_L, Z_A], dim=0) # (L,B,D)
            Z_V = self.tap_v(Z_V.transpose(0, 1)).transpose(0, 1) 

            # Z_V = torch.cat([Z_L, Z_A], dim=2) # (L,B,D)
            # Z_V = self.ta_v(Z_V.transpose(1, 2)).transpose(1, 2) 

            Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
            Z_VL = torch.cat([Z_V, Z_L], dim=0)
            Z_VA = torch.cat([Z_V, Z_A], dim=0)
            Z_VC = self.ln_v1(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
            Z_Vf = self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
            Z_Vh = self.ln_v1(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
            # generated_video = Z_Vh 
            # generated_text = Z_L 
            # generated_audio = Z_A 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A +  x_a_noise
            generated_video =  Z_Vh 
        

        elif missing_mode == 3:#(-T,-A,V)
            # Z_L = text_query
            # Z_A = audio_query 
            
            P_L = self.vp_t(Z_V.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            Z_L = torch.cat([prefixT, P_L], dim=0) #(L,B,D)
            P_A = self.vp_a(Z_V.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            Z_A = torch.cat([prefixA, P_A], dim=0) #(L,B,D)

            # Z_L = self.v_t(Z_V.transpose(1, 2)).transpose(1, 2) 
            # Z_A = self.v_a(Z_V.transpose(1, 2)).transpose(1, 2) 

            # Z_L = torch.cat([text_prompt_exp, Z_V], dim=0) # (L,B,D)
            # Z_L = self.vp_t(Z_L.transpose(0, 1)).transpose(0, 1) 
            # Z_A = torch.cat([audio_prompt_exp, Z_V], dim=0) # (L,B,D)
            # Z_A = self.vp_a(Z_A.transpose(0, 1)).transpose(0, 1) 

            Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)
            Z_LA = torch.cat([Z_L, Z_A], dim=0)
            Z_LV = torch.cat([Z_L, Z_V], dim=0)
            Z_LC = self.ln_l1(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
            Z_Lf = self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
            Z_Lh = self.ln_l1(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)

            Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0)
            Z_AL = torch.cat([Z_A, Z_L], dim=0)
            Z_AV = torch.cat([Z_A, Z_V], dim=0)
            Z_AC = self.ln_a1(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
            Z_Af = self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
            Z_Ah = self.ln_a1(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)

            # generated_text = Z_Lh 
            # generated_audio = Z_Ah 
            # generated_video = Z_V 
            generated_text = Z_Lh 
            generated_audio = Z_Ah 
            generated_video = Z_V + x_v_noise ###本质是A模态在训练

        elif missing_mode == 4:#(-T,A,-V)
            # Z_L = text_query  
            # Z_V = video_query

            # Z_L = self.a_t(Z_A.transpose(1, 2)).transpose(1, 2) 
            # Z_V = self.a_v(Z_A.transpose(1, 2)).transpose(1, 2) 

            Z_L = torch.cat([text_prompt_exp, Z_A], dim=0) # (L,B,D)
            Z_L = self.ap_t(Z_L.transpose(0, 1)).transpose(0, 1) 
            Z_V = torch.cat([video_prompt_exp, Z_A], dim=0) # (L,B,D)
            Z_V = self.ap_v(Z_V.transpose(0, 1)).transpose(0, 1) 
        
            Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)
            Z_LA = torch.cat([Z_L, Z_A], dim=0)
            Z_LV = torch.cat([Z_L, Z_V], dim=0)
            Z_LC = self.ln_l1(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
            Z_Lf = self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
            Z_Lh = self.ln_l1(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)

            Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
            Z_VL = torch.cat([Z_V, Z_L], dim=0)
            Z_VA = torch.cat([Z_V, Z_A], dim=0)
            Z_VC = self.ln_v1(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
            Z_Vf = self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
            Z_Vh = self.ln_v1(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
 
            # generated_video = Z_Vh 
            # generated_text = Z_Lh 
            # generated_audio = Z_A
            generated_text = Z_Lh 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_Vh 
        
        elif missing_mode == 5:#(T,-A,-V)
            # Z_A = a_query = self.audio_prompt #(64,1,128)
            # Z_V = v_query = self.video_prompt  #(64,1,128)
           
            Z_A = torch.cat([audio_prompt_exp, Z_L], dim=0) # (L,B,D)
            Z_A = self.tp_a(Z_A.transpose(0, 1)).transpose(0, 1) 
            Z_V = torch.cat([video_prompt_exp, Z_L], dim=0) # (L,B,D)
            Z_V = self.tp_v(Z_V.transpose(0, 1)).transpose(0, 1) 
           
            # Z_A = self.t_a(Z_L.transpose(1, 2)).transpose(1, 2) 
            # Z_V = self.t_v(Z_L.transpose(1, 2)).transpose(1, 2) 

            Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0)
            Z_AL = torch.cat([Z_A, Z_L], dim=0)
            Z_AV = torch.cat([Z_A, Z_V], dim=0)
            Z_AC = self.ln_a1(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
            Z_Af = self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
            Z_Ah = self.ln_a1(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)

            Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
            Z_VL = torch.cat([Z_V, Z_L], dim=0)
            Z_VA = torch.cat([Z_V, Z_A], dim=0)
            Z_VC = self.ln_v1(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
            Z_Vf = self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
            Z_Vh = self.ln_v1(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)

            # generated_audio = Z_Ah 
            # generated_video = Z_Vh
            # generated_text = Z_L 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_Ah 
            generated_video = Z_Vh 
        else:
            # generated_audio = Z_A 
            # generated_video = Z_V 
            # generated_text =  Z_L 
            generated_text = Z_L + x_l_noise 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 
        
        Z_Lh = generated_text
        Z_Ah = generated_audio
        Z_Vh = generated_video


        #MulT核心逻辑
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
        ### end if length == 1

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
        return x + encoding[:, :x.size(1)]#保证位置编码的长度和输入序列长度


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


#学习和优化“提示向量（prompt vectors）
#使用 预定义的文本上下文（prompt） 或 随机初始化的上下文 来生成上下文向量，并在训练过程中调整这些上下文向量。
#模型返回了调整后的上下文向量
class PromptLearner(nn.Module):
    def __init__(self, tokenizer, roberta_model, isT):
        super().__init__()
        n_ctx = 4 #4   # 上下文的词数（或上下文向量的数量）
        ctx_init = "a description of sentiment" # "a photo of a" # 通过一个预定义的文本上下文（ctx_init）来初始化上下文向量
        dtype = torch.float32 # torch.float16 # 使用的张量数据类型
        ctx_dim = 1024 # text dim 每个上下文向量的维度
        p_dim = 64 # prompt dim #提示（prompt）向量的维度
        self.isT = isT  # 判断是否使用预定义的提示分词器
        if isT == True:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ") #"a photo of a" # 替换下划线为普通空格
            n_ctx = len(ctx_init.split(" ")) #4   #n_ctx 会被重新定义为 ctx_init 中单词的数量
            #tokenizer（通常是像 RoBERTa 这样的预训练模型的分词器）将 ctx_init 转换为模型可以理解的 token IDs（数字化的单词表示）
            tokenized_prompts = tokenizer(#将 ctx_init 转化为 token IDs
                ctx_init,        
                max_length = 96,                                
                padding = "max_length",     # Pad to the specified max_length. # 填充到最大长度
                truncation = True,          # Truncate to the specified max_length.  # 如果超过最大长度，进行截断
                add_special_tokens = True,  # Whether to insert [CLS], [SEP], <s>, etc.    # 添加特殊标记（如 [CLS], [SEP] 等）
                return_attention_mask = True)   # [1,96]  # 返回 attention mask
            #将 tokenized_prompts["input_ids"] 和 tokenized_prompts["attention_mask"] 转换成 PyTorch 张量，并且通过 unsqueeze(0) 在第一个维度上增加一个维度，使其形状变为 [1, 96]
            self.tokenized_prompts = torch.tensor(tokenized_prompts["input_ids"], dtype=torch.long).unsqueeze(0) # list:96 -->torch.Tensor [1,96]
            self.tokenized_mask = torch.tensor(tokenized_prompts["attention_mask"], dtype=torch.long).unsqueeze(0)  # 转换为张量，形状为 [1, 96]
            with torch.no_grad(): # 传入 RoBERTa 模型，得到其嵌入（embedding）
                raw_embedding = roberta_model(self.tokenized_prompts ,self.tokenized_mask , return_dict=True)
                embedding = raw_embedding["last_hidden_state"]  #[1,96,1024]
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :] #[4,1024] # 从嵌入中获取上下文向量（上下文向量是由输入的上下文生成的）
           #三维张量（tensor）的索引方式，包含三个维度：批次大小、序列长度（token 数量）、和嵌入维度。 
           # #取的是第一个样本（因为批次大小为 1），从位置 1 开始，取 n_ctx 个 token 对应的嵌入（因为第一个 token 通常是 [CLS]，所以从第二个 token 开始取）。
           #: 表示选择该维度的所有元素，这里的意思是选取每个 token 的完整嵌入向量（即 1024 维的表示）。
           # 结果是一个形状为 [4, 1024] 的张量
            prompt_prefix = ctx_init #"a photo of a"# 使用初始化的上下文作为 prompt
        else:
            # random initialization
            ctx_vectors = torch.empty(n_ctx, p_dim, dtype=dtype)# 随机初始化上下文向量
            nn.init.normal_(ctx_vectors, std=0.02)# 使用标准正态分布初始化

        self.ctx = nn.Parameter(ctx_vectors) #[4,1024] 可学习的// [4, 64]# 将上下文向量设置为模型的可学习参数
        self.n_ctx = n_ctx #4
        
         # 定义一个全连接网络用于将上下文向量映射到较低维度的 prompt 向量（prompt 用于后续的任务）
        self.meta_net_tp= nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(ctx_dim, ctx_dim // 8)), # ctx_dim=1024
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(ctx_dim // 8, p_dim)) # 64
        ]))

        # self.meta_net_at = nn.Sequential(OrderedDict([
        #     ("linear1", nn.Linear(a_dim, a_dim // 6)), # a_dim=768
        #     ("relu", nn.ReLU(inplace=True)),
        #     ("linear2", nn.Linear(a_dim // 6, p_dim))
        # ]))
        # self.meta_net_vt = nn.Sequential(OrderedDict([
        #     ("linear1", nn.Linear(v_dim, v_dim)), # v_dim=64
        #     ("relu", nn.ReLU(inplace=True)),
        #     ("linear2", nn.Linear(v_dim, p_dim))
        # ]))

    def forward(self, b): #(1, 1024)
        ctx = self.ctx                     # (n_ctx, ctx_dim) (4,1024)
        ctx_batch = ctx.unsqueeze(0).expand(b, -1, -1) #(B,4,1024)
        if self.isT == True:
            ctx_batch = self.meta_net_tp(ctx_batch)
        # if index == 0: ## get text features bias
        #      bias = self.meta_net_tp(features)  # (batch, ctx_dim) (B,1024)-->(B,64)
        # if index == 1:## get auido features bias
        #      bias = self.meta_net_at(features)  # (batch, ctx_dim) (B,768)-->(B,64)
        # if index == 2:## get video features bias
        #      bias = self.meta_net_vt(features)  # (batch, ctx_dim) (B,64)-->(B,64)
        # bias = bias.unsqueeze(1)                # (batch, 1, ctx_dim) (B,1,64)
        # T_ctx_shifted = ctx_batch + bias        # (batch, n_ctx, ctx_dim) (B,4,64)
        
        return  ctx_batch #[B, 4, 64]

