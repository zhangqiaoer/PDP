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

__all__ = ['MMPromptModel_03_learner']
'''
MOSI

student model : 去掉Video_model加载mosi-T.pth; 加上Video_model加载mosi-TV.pth
用于missing rate 0-0.7的实验
'''
class MMPromptModel_03_learner(nn.Module):
    def __init__(self, args):
        super(MMPromptModel_03_learner, self).__init__()
        self.aligned = args.need_data_aligned
        self.return_recovery_features = getattr(args, "return_recovery_features", False)
        self.debug_recovery_features = getattr(args, "debug_recovery_features", False)
        self.debug_recovery_limit = getattr(args, "debug_recovery_limit", 3)
        self._debug_recovery_prints = 0
        #数据集的时序长度与特征维度配置（覆盖MOSI/MOSEI/CH-SIMS）
        #len-dim mosi(96,299,500) (1024,768,20); mosei(96,299,500) mosei(1024,768,35); sims(64,299,55) (768,768,709);
        # if args.datasetName == 'sims':
        #     # load text pre-trained model
        #     # load audio pre-trained model
        #     self.tlen_original, self.alen_original, self.vlen_original = (64,299,55)
        #     self.text_dim_original, self.audio_dim_original, self.video_dim_original = (768,768,709)
        if args.datasetName == 'mosei':
            self.tlen_original, self.alen_original, self.vlen_original = (96,299,500)
            self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,35)
            self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 
            self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio
            if getattr(args, 'freeze_pretrained_encoders', False):
                for p in self.text_model.parameters():
                    p.requires_grad = False
                for p in self.data2vec_model.parameters():
                    p.requires_grad = False
       
        # ###mosi# 原始时序长度：文本96token、音频299帧、视觉500帧（与教师模型一致，确保知识蒸馏兼容性）
        # self.tlen_original, self.alen_original, self.vlen_original = (96,299,500) # args.seq_lens #mosi:(50,375,500) mosei:(50, 375,500)
        # # # 原始特征维度：文本1024维（RoBERTa输出）、音频768维（Data2Vec输出）、视觉20维（AU特征）
        # self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,20)# args.feature_dims #768,5, 20
        
        # #模型输入的特征提取，具体来说是加载文本、音频和视觉数据的 编码器 部分
        #  # 文本编码器：加载英文RoBERTa-Large（与教师模型一致，确保特征分布对齐，便于知识蒸馏）
        # self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 
        # self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio
         # 视觉编码器：自定义AuViSubNet（基于LSTM的视觉特征提取，适配面部动作单元（AU）特征）
        self.video_model = AuViSubNet(self.video_dim_original, args.v_lstm_hidden_size, 64, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)# 输入20维，隐藏层维度由超参数指定，输出64维

        ###Transformer Encoder Parameter# Transformer Encoder参数（与教师模型一致，确保跨模态/自注意力计算兼容）
        self.num_heads = args.num_heads
        self.layers = args.layers #5
        self.attn_dropout = args.attn_dropout
        self.relu_dropout = args.relu_dropout
        self.res_dropout = args.res_dropout
        self.embed_dropout = args.embed_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.attn_mask = args.attn_mask

        ### 0- Text Bert # 0- 文本BERT编码器（注释：备用方案，默认使用RoBERTa）
        # self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)

        ## 1--Align-模态对齐配置（统一三模态时序长度与特征维度，适配提示学习）
        self.tlen, self.alen, self.vlen = 64, 64, 64#64,64,64
        # text_in, audio_in, video_in = args.feature_dims #768,5, 20
        # 提示学习核心参数（实验验证的最优配置）
        self.prompt_length = 4 #4/ 16== args.prompt_length# 提示长度（实验中对比4/16，最终选择4以平衡性能与参数效率，
        #args.prompt_dim = 30
        self.prompt_dim = 64 # 64# 提示维度（统一模态特征维度，便于跨模态交互）
         # feature filter# 模态特征过滤器（MFF，模态预处理组件，去除噪声特征）
        self.text_filter = ModalFeatureFilter(self.text_dim_original)
        self.audio_filter = ModalFeatureFilter(self.audio_dim_original)
        # self.vedio_filter = ModalFeatureFilter(self.video_dim_original)
        self.vedio_filter = ModalFeatureFilter(64)
        
         # MLP层：实现模态特征的维度压缩与时序长度对齐
        self.text_dim_mlp = MLPLayer(self.text_dim_original, self.prompt_dim)
        self.audio_dim_mlp = MLPLayer(self.audio_dim_original, self.prompt_dim)
        # self.video_dim_mlp = MLPLayer(self.video_dim_original, self.prompt_dim)
        self.video_dim_mlp = MLPLayer(64, self.prompt_dim)
        self.text_len_mlp = MLPLayer(self.tlen_original, self.tlen)
        self.audio_len_mlp = MLPLayer(self.alen_original, self.alen)
        self.video_len_mlp = MLPLayer(self.vlen_original, self.vlen)
    
       #P-1 生成提示与跨注意力组件（支撑PMGM模块的模态生成）
        #layer_norm_eps=1e-5
        d_model = 64
        self.posi_encoding = PositionalEncoding(d_model)
        self.ln = nn.LayerNorm(d_model, eps=1e-5)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn_l = FFN(d_model, d_model)
        self.ffn_a = FFN(d_model, d_model)
        self.ffn_v = FFN(d_model, d_model)

        # 生成提示（模态缺失生成的核心，可训练向量）
        self.prompt_learner_T = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))  # 文本生成提示：形状（prompt_length, 1, prompt_dim），初始化为全零，训练中学习生成文本特征
        self.prompt_learner_V = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))
        self.prompt_learner_A = nn.Parameter(torch.zeros(self.prompt_length, 1, self.prompt_dim))
        #通过 nn.Parameter 创建的，因此它们会成为模型的可训练参数。虽然开始时是零，但在训练过程中，模型会通过梯度下降调整它们的值。

        #模态生成MLP（PMGM模块的变换网络，用于从可用模态生成缺失模态）
        ### 9 种（覆盖所有单模态/双模态缺失）
        # self.avp_t = MLPLayer(
        #     self.prompt_length + self.alen + self.vlen, self.tlen , True
        # )
        # self.tvp_a = MLPLayer(
        #     self.prompt_length + self.tlen + self.vlen, self.alen, True
        # )
        # self.tap_v = MLPLayer(
        #     self.prompt_length + self.tlen + self.alen, self.vlen, True
        # )

        # self.vp_t = MLPLayer(
        #     self.prompt_length + self.vlen, self.tlen, True
        # )
        # self.vp_a = MLPLayer(
        #    self.prompt_length + self.vlen, self.alen, True
        # )
        # self.ap_t = MLPLayer(
        #     self.prompt_length + self.alen, self.tlen, True
        # )
        # self.ap_v = MLPLayer(
        #     self.prompt_length + self.alen, self.vlen, True
        # )
        # self.tp_a = MLPLayer(
        #     self.prompt_length + self.tlen, self.alen, True
        # )
        # self.tp_v = MLPLayer(
        #    self.prompt_length + self.tlen, self.vlen, True
        # )
        ### 3种 # 核心9种生成场景（覆盖6种模态缺失模式
        self.inversion_t = MLPLayer(# 1. 从音频+视觉生成文本（文本缺失，missing_mode=0）
            self.prompt_length + self.alen + self.vlen, self.tlen, True
        )
        self.inversion_a = MLPLayer(  # 2. 从文本+视觉生成音频（音频缺失，missing_mode=1）
            self.prompt_length + self.tlen + self.vlen, self.alen, True
        )
        self.inversion_v = MLPLayer( # 3. 从文本+音频生成视觉（视觉缺失，missing_mode=2）
           self.prompt_length + self.tlen + self.alen, self.vlen, True
        )
        self.inversion_a2t = MLPLayer(# 4. 从音频生成文本（文本+视觉缺失，missing_mode=3）
            self.prompt_length + self.alen, self.tlen, True
        )
        self.inversion_a2v = MLPLayer( # 5. 从音频生成视觉（文本+视觉缺失，missing_mode=3）
            self.prompt_length + self.alen, self.vlen, True
        )
        self.inversion_v2t = MLPLayer(# 6. 从视觉生成文本（音频+文本缺失，missing_mode=4）
           self.prompt_length + self.vlen, self.tlen, True
        )
        self.inversion_v2a = MLPLayer( # 7. 从视觉生成音频（音频+文本缺失，missing_mode=4）
           self.prompt_length + self.vlen, self.alen, True
        )
        self.inversion_t2a = MLPLayer( # 8. 从文本生成音频（音频+视觉缺失，missing_mode=5）
           self.prompt_length + self.tlen, self.alen, True
        )
        self.inversion_t2v = MLPLayer( # 9. 从文本生成视觉（音频+视觉缺失，missing_mode=5）
           self.prompt_length + self.tlen, self.vlen, True
        )
        
        ##3种 去掉prompt（实验验证“提示增强”对性能的提升
        # self.inversion_t = MLPLayer(
        #     self.alen + self.vlen, self.tlen, True
        # )
        # self.inversion_a = MLPLayer(
        #     self.tlen + self.vlen, self.alen, True
        # )
        # self.inversion_v = MLPLayer(
        #     self.tlen + self.alen, self.vlen, True
        # )
       
        # HAT（混合注意力Transformer，多模态交互核心）
        self.cross_modal_attn_l = self.get_network(self_type="cross_model_atten") # l:K; generative modality# 文本为键的跨模态注意力
        self.cross_modal_attn_a = self.get_network(self_type="cross_model_atten") # a:K; generative modality
        self.cross_modal_attn_v = self.get_network(self_type="cross_model_atten") # v:K; generative modality # 视觉为键的跨模态注意力

        ## 2. Crossmodal Attentions ## 2. 跨模态注意力层（6组，覆盖所有模态两两交互，与教师模型一致）
        self.trans_l_with_a = self.get_network(self_type="la")
        self.trans_l_with_v = self.get_network(self_type="lv")

        self.trans_a_with_l = self.get_network(self_type="al")
        self.trans_a_with_v = self.get_network(self_type="av")

        self.trans_v_with_l = self.get_network(self_type="vl")
        self.trans_v_with_a = self.get_network(self_type="va")

        # 3. Self Attentions (Could be replaced by LSTMs, GRUs, etc.)
         # 3. 自注意力层（3组，建模单模态内部时序依赖，与教师模型一致）
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3)
        
        # 4-fusion
        # the post_fusion layers
        # 4- 预测头（多模态融合与单模态预测，与教师模型结构一致，确保知识蒸馏损失计算兼容）
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)#(768+32+16 --> 128) (32+32+32-->128)
        self.post_fusion_layer_1 = nn.Linear(self.prompt_dim*9, args.post_fusion_dim)# 输入576维（9×64）
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text # 文本单模态预测头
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

    
    #生成适配的 Transformer 编码器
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
   
   #添加高斯噪声
    def add_gaussian_noise(self, x):
        # # 计算特征的均值与标准差（沿时序维度，保留批次与特征维度）
        mu = x.mean(dim=(1), keepdim=True)    # (B, 1, D)
        sigma = x.std(dim=(1), keepdim=True)  # (B, 1, D)
        ## 生成与特征分布一致的高斯噪声（避免噪声破坏原始分布）
        gaussian_noise = x * sigma + mu  # 直接广播运算   # 广播运算，适配批次内每个样本的分布
        return gaussian_noise
    
    # # 生成标准高斯噪声（均值0，标准差1）
    def add_gaussian_noise_1(self, tensor, mean=0, std=1):
        noise = torch.randn(tensor.size()) * std + mean
        noisy_tensor = tensor + noise.to(tensor.device) # 为特征添加噪声（增强模型对噪声的鲁棒性，适配真实场景）
        return noisy_tensor

   #生成缺失模态特征（ PMGM 模块实现）
    def generate_complete_data(self, x_l, x_a, x_v, missing_mode):
        x_l, x_a, x_v = x_l.unsqueeze(dim=0), x_a.unsqueeze(dim=0), x_v.unsqueeze(dim=0)#(1,L,D) (1,L,D) (1,L,D) # 扩展批次维度（适配单样本处理，输入为单样本特征）
        x_l_noise = self.add_gaussian_noise(x_l).permute(1,0,2)
        x_a_noise = self.add_gaussian_noise(x_a).permute(1,0,2)# 为可用模态添加高斯噪声（增强鲁棒性，模拟真实噪声）
        x_v_noise = self.add_gaussian_noise(x_v).permute(1,0,2)
        Z_L = x_l.permute(1,0,2) #(1,64,128)(B,L,D)-->(L,B,D)  # 转置特征格式：(B,L,D)→(L,B,D)（适配Transformer输入）
        Z_A = x_a.permute(1,0,2)  #(1,64,128)-->(64,1,128)
        Z_V = x_v.permute(1,0,2) #(1,64,128)-->(64,1,128)

        #Generate针对6种缺失模式生成缺失模态特征

                #Generate针对6种缺失模式生成缺失模态特征
        if missing_mode == 6:#(T,A,V)
            generated_text = Z_L
            generated_audio = Z_A
            generated_video = Z_V
        elif missing_mode == 0:#(-T,A,V)


        # if missing_mode == 0:#(-T,A,V)
            
            ### Inversion t
            # # 拼接“文本生成提示+可用模态特征”（生成提示引导特征生成方向）
            P_L = torch.cat([self.prompt_learner_T, Z_A, Z_V], dim=0) # (L,B,D) -> (2L+PL,B,2)
            # 变换网络（MLP）将拼接特征映射为文本特征（时序长度对齐到tlen=64）
            Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) #(L,B,D)
            ### Inversion t, 无prompt无提示生成方案（实验验证“提示增强”的必要性
            # P_L = torch.cat([Z_A, Z_V], dim=0) # (L,B,D) -> (2L+PL,B,2)
            # Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) #(L,B,D)
           
            ### method 2:
            # P_L = torch.cat([Z_A, Z_V], dim=0) # (2L,B,D)
            # P_L = self.avp_t(P_L.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            # Z_L = torch.cat([prefix_T, P_L], dim=0) #(L,B,D)

            # generated_text = Z_Lh 
            # generated_audio = Z_A 
            # generated_video = Z_V 
            # 组装生成结果：生成文本+带噪声的可用模态（音频+视觉）

            generated_text = Z_L 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 
        elif missing_mode == 1:#(T,-A,V)

            ### Iinversion A:
            P_A = torch.cat([self.prompt_learner_A , Z_L, Z_V], dim=0) # (L,B,D)
            Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 
            
            # P_A = torch.cat([Z_L, Z_V], dim=0) # (L,B,D)
            # Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 
            
            ### method 1:
            # P_A = torch.cat([prefix_A , Z_L, Z_V], dim=0) # (L,B,D)
            # Z_A = self.tvp_a(P_A.transpose(0, 1)).transpose(0, 1) 
        
            # # P_A = torch.cat([Z_L, Z_V], dim=2) # (L,B,D)
            # # P_A = self.tv_a(P_A.transpose(1, 2)).transpose(1, 2) 
            # # Z_A = self.audio_prompt +  P_A

            # generated_audio = Z_Ah 
            # generated_text = Z_L 
            # generated_video = Z_V 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A 
            generated_video = Z_V + x_v_noise 
        elif missing_mode == 2:#(T,A,-V)
            
            ### Inversion V:
            P_V = torch.cat([self.prompt_learner_V, Z_L, Z_A], dim=0) # (L,B,D)
            Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # P_V = torch.cat([Z_L, Z_A], dim=0) # (L,B,D)
            # Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1)
            
            ### method 1:
            # P_V = torch.cat([prefix_V, Z_L, Z_A], dim=0) # (L,B,D)
            # Z_V = self.tap_v(P_V.transpose(0, 1)).transpose(0, 1) 

            # # P_V = torch.cat([Z_L, Z_A], dim=0) # (L,B,D)
            # # P_V = self.tap_v(P_V.transpose(0, 1)).transpose(0, 1) 
            # # Z_V = torch.cat([prefix_V, P_V], dim=0) #(L,B,D)
            
            # generated_video = Z_Vh 
            # generated_text = Z_L 
            # generated_audio = Z_A 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A +  x_a_noise
            generated_video =  Z_V 
        elif missing_mode == 3:#(-T,-A,V)# 模式3：文本+音频缺失（可用模态：视觉）
           
            # # Inversion
            P_L = torch.cat([self.prompt_learner_T, Z_V], dim=0) # (L,B,D)
            Z_L = self.inversion_v2t(P_L.transpose(0, 1)).transpose(0, 1) 
            P_A = torch.cat([self.prompt_learner_A, Z_V], dim=0) # (L,B,D)
            Z_A = self.inversion_v2a(P_A.transpose(0, 1)).transpose(0, 1) 
    
            # P_L = torch.cat([ Z_V, Z_V], dim=0) # (L,B,D)
            # Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) 
            # P_A = torch.cat([ Z_V, Z_V], dim=0) # (L,B,D)
            # Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 
            
            # # method 1
            # P_L = torch.cat([prefix_T, Z_V], dim=0) # (L,B,D)
            # Z_L = self.vp_t(P_L.transpose(0, 1)).transpose(0, 1) 
            # P_A = torch.cat([prefix_A, Z_V], dim=0) # (L,B,D)
            # Z_A = self.vp_a(P_A.transpose(0, 1)).transpose(0, 1) 
            
            # # method 2
            # # P_L = self.vp_t(Z_V.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            # # Z_L = torch.cat([prefix_T, P_L], dim=0) #(L,B,D)
            # # P_A = self.vp_a(Z_V.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            # # Z_A = torch.cat([prefix_A, P_A], dim=0) #(L,B,D)

            
            # generated_text = Z_Lh 
            # generated_audio = Z_Ah 
            # generated_video = Z_V 
            generated_text = Z_L
            generated_audio = Z_A 
            generated_video = Z_V + x_v_noise 

        elif missing_mode == 4:#(-T,A,-V)
            # Z_L = t_query = self.text_prompt 
            # Z_V = v_query = self.video_prompt 
            
            # # Inversion
            P_L = torch.cat([self.prompt_learner_T, Z_A], dim=0) # (L,B,D)
            Z_L = self.inversion_a2t(P_L.transpose(0, 1)).transpose(0, 1) 
            P_V = torch.cat([self.prompt_learner_V, Z_A], dim=0) # (L,B,D)
            Z_V = self.inversion_a2v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # P_L = torch.cat([ Z_A, Z_A], dim=0) # (L,B,D)
            # Z_L = self.inversion_t(P_L.transpose(0, 1)).transpose(0, 1) 
            # P_V = torch.cat([ Z_A, Z_A], dim=0) # (L,B,D)
            # Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1) 
           
            # method 1
            # P_L = torch.cat([prefix_T, Z_A], dim=0) # (L,B,D)
            # Z_L = self.ap_t(P_L.transpose(0, 1)).transpose(0, 1) 
            # P_V = torch.cat([prefix_V, Z_A], dim=0) # (L,B,D)
            # Z_V = self.ap_v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # # P_L = self.ap_t(Z_A.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            # # Z_L = torch.cat([prefix_T, P_L], dim=0) #(L,B,D)
            # # P_V = self.ap_v(Z_A.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            # # Z_V = torch.cat([prefix_V, P_V], dim=0) #(L,B,D)
            
            # # P_L = self.a_t(Z_A.transpose(1, 2)).transpose(1, 2) 
            # # Z_L =  self.text_prompt +  P_L
            # # P_V = self.a_v(Z_A.transpose(1, 2)).transpose(1, 2)
            # # Z_V = self.video_prompt +  P_V 
 
            # generated_video = Z_Vh 
            # generated_text = Z_Lh 
            # generated_audio = Z_A
            generated_text = Z_L
            generated_audio =  Z_A + x_a_noise 
            generated_video = Z_V
        elif missing_mode == 5:#(T,-A,-V)
            
            # # Inversion
            P_A = torch.cat([self.prompt_learner_A, Z_L], dim=0) # (L,B,D)
            Z_A = self.inversion_t2a(P_A.transpose(0, 1)).transpose(0, 1) 
            P_V = torch.cat([self.prompt_learner_V, Z_L], dim=0) # (L,B,D)
            Z_V = self.inversion_t2v(P_V.transpose(0, 1)).transpose(0, 1)
            
            # P_A = torch.cat([ Z_L, Z_L], dim=0) # (L,B,D)
            # Z_A = self.inversion_a(P_A.transpose(0, 1)).transpose(0, 1) 
            # P_V = torch.cat([ Z_L, Z_L], dim=0) # (L,B,D)
            # Z_V = self.inversion_v(P_V.transpose(0, 1)).transpose(0, 1)
           
            # # method 1
            # P_A = torch.cat([prefix_A, Z_L], dim=0) # (L,B,D)
            # Z_A = self.tp_a(P_A.transpose(0, 1)).transpose(0, 1) 
            # P_V = torch.cat([prefix_V, Z_L], dim=0) # (L,B,D)
            # Z_V = self.tp_v(P_V.transpose(0, 1)).transpose(0, 1) 
            
            # # P_A = self.tp_a(Z_L.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            # # Z_A = torch.cat([prefix_A, P_A], dim=0) #(L,B,D)
            # # P_V = self.tp_v(Z_L.transpose(0, 1)).transpose(0, 1) #(L-LP,B,D)
            # # Z_V = torch.cat([prefix_V, P_V], dim=0) #(L,B,D)

            # # P_A = self.t_a(Z_L.transpose(1, 2)).transpose(1, 2) 
            # # Z_A = self.audio_prompt +  P_A
            # # P_V = self.t_v(Z_L.transpose(1, 2)).transpose(1, 2) 
            # # Z_V = self.video_prompt +  P_V

            # generated_audio = Z_Ah 
            # generated_video = Z_Vh
            # generated_text = Z_L 
            generated_text =  Z_L + x_l_noise 
            generated_audio = Z_A
            generated_video = Z_V
        else:# 无缺失：所有模态添加噪声（模拟真实场景）
            # generated_audio = Z_A 
            # generated_video = Z_V 
            # generated_text =  Z_L 
            generated_text = Z_L + x_l_noise 
            generated_audio = Z_A + x_a_noise 
            generated_video = Z_V + x_v_noise 

             # 返回生成的“完整”模态特征（含生成的缺失模态与带噪声的可用模态）
        return generated_text, generated_audio, generated_video


    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, 
                 vision_feature, vision_mask, missing_mode):
        # audio, audio_lengths = audio #(32,375,5)
        # video, video_lengths = video #(32,500,20)

        text_raw = text_inputs #(32,3,50)
        # text_bert = self.text_model(text)#[32,50,768]
         #1. 单模态特征提取（与教师模型一致）特征提取：从每种模态（文本、音频、视觉）中提取到的特征。
        #Text
        #用预训练的 RoBERTa 模型（self.text_model）对文本进行编码，生成文本的 最后一层隐藏状态（T_last_hidden_state），即每个单词的表示
        raw_output = self.text_model(text_inputs, text_mask, return_dict=True)        
        T_last_hidden_state = raw_output["last_hidden_state"] # [b,96,1024]
        # input_pooler = raw_output["pooler_output"]  # Shape is [batch_size, 1024]
        text_bert =  T_last_hidden_state # 文本原始特征
        b = text_bert.size(0) # 批次大小
        # prompt_prefixT = self.prompt_learner_T.expand(b, -1, -1) #(B,4,64)

        #Audio 用预训练的 Data2Vec 模型对音频数据进行编码，生成音频的 隐藏状态（A_hidden_states），即音频的时序特征表示。
        audio_out = self.data2vec_model(audio_inputs, audio_mask, output_attentions=True)
        A_hidden_states = audio_out.last_hidden_state  # [b,299,768]
        audio = A_hidden_states
       
        #Vision是一个自定义的模型（基于 LSTM 的视觉编码器），它处理视觉特征 vision_feature，并生成视觉特征的时序表示。
        #vision_feature 的形状是 [batch_size, num_frames, feature_dim]（在此例中为 [batch_size, 500, 20]），
        # 经过视觉模型处理后，输出的 video 将具有形状 [batch_size, 500, 64]，即每一帧的特征将被映射到 64 维的表示空间。
        # video = vision_feature # [b,500,20]
        video_lengths = torch.full((vision_feature.size(0),), 500)  # (b,) 生成视觉帧长度（MOSI视觉固定500帧）
        video_lengths = video_lengths.cpu().to(torch.int64) 
        #视觉编码：输入[batch_size,500,20]→输出时序特征[batch_size,500,64]
        video, _ = self.video_model(vision_feature, video_lengths)#(b,500,64) --> (b,500,64)|(b,64)

        debug_recovery = (
            self.debug_recovery_features
            and self.return_recovery_features
            and self._debug_recovery_prints < self.debug_recovery_limit
        )
        if debug_recovery:
            def debug_feat(name, x):
                with torch.no_grad():
                    pooled = x.mean(dim=1) if x.dim() == 3 else x
                    rounded = torch.round(pooled.detach().cpu() * 1e5) / 1e5
                    print(
                        name,
                        "shape=", tuple(x.shape),
                        "pooled_std_mean=", pooled.std(dim=0).mean().item(),
                        "pooled_unique~=", torch.unique(rounded, dim=0).shape[0],
                        "norm_mean=", pooled.norm(dim=-1).mean().item(),
                        flush=True,
                    )

            print(f"[recovery-debug batch {self._debug_recovery_prints + 1}]", flush=True)
            debug_feat("audio_inputs", audio_inputs)
            debug_feat("vision_feature", vision_feature)
            debug_feat("audio_after_data2vec", audio)
            debug_feat("video_after_lstm", video)
            if video.size(0) >= 2:
                print(
                    "video sample diff=",
                    (video[0] - video[1]).abs().mean().item(),
                    "video y norm=",
                    video.norm(dim=-1).mean().item(),
                    flush=True,
                )
 
        ###Structure 0--Align# 特征过滤：去除噪声，保留有效情感信息（MFF模块
        text_bert = self.text_filter(text_bert)
        audio = self.audio_filter(audio)
        video  = self.vedio_filter(video)
        if debug_recovery:
            debug_feat("audio_after_filter", audio)
            debug_feat("video_after_filter", video)

        #MLP层实现特征维度压缩与时序长度对齐（参数更少，泛化性更强）  对齐时序长度和特征维度
        text_emb = self.text_dim_mlp(text_bert.transpose(1,2)).transpose(1, 2) #(B,L,D)(32,50,64)
        s_l =  self.text_len_mlp(text_emb) #(B,L,D)
        audio_emb = self.audio_dim_mlp(audio.transpose(1,2)).transpose(1,2)
        if debug_recovery:
            debug_feat("audio_emb", audio_emb)
        s_a =  self.audio_len_mlp(audio_emb) #(B,L,D)
        video_emb = self.video_dim_mlp(video.transpose(1,2)).transpose(1,2)
        if debug_recovery:
            debug_feat("video_emb", video_emb)
        s_v =  self.video_len_mlp(video_emb) #(B,L,D)
        if debug_recovery:
            debug_feat("s_a", s_a)
            debug_feat("s_v", s_v)

        # 添加位置编码：为对齐后的特征补充时序信息（Transformer必需）
        proj_x_l = self.posi_encoding(s_l) #(B,L,D)(32,64,64)
        proj_x_a = self.posi_encoding(s_a)
        proj_x_v = self.posi_encoding(s_v) 
        if debug_recovery:
            debug_feat("proj_x_a", proj_x_a)
            debug_feat("proj_x_v", proj_x_v)
            self._debug_recovery_prints += 1
        
        # 缺失模态生成（ PMGM 模块调用）
        ###Structure 1 -- Missing Modality Generative Module
        Z_L = proj_x_l #(B,L,D)(32,64,64)# 对齐后的文本特征（[B,64,64]）
        Z_A = proj_x_a 
        Z_V = proj_x_v 

        ss_l, ss_a, ss_v = None, None, None
        for idx in range(len(text_raw)): # 逐样本生成缺失模态特征（处理批次内不同样本的不同缺失模式）
            s_l_temp, s_a_temp, s_v_temp = self.generate_complete_data(
                Z_L[idx], Z_A[idx], Z_V[idx], missing_mode[idx])
            #Z_L[idx], Z_A[idx], Z_V[idx], missing_mode[idx]
            if ss_l is None:# 拼接批次维度（初始化或累加）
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
        
        ###Structure 2 -- Muti-level Modality Interaction （MCIM，关键组件）
        ## 结构2：多粒度模态交互（HAT，混合注意力Transformer
        Z_LAV = torch.cat([ss_l, ss_a, ss_v], dim=0)
        Z_LA = torch.cat([ss_l, ss_a], dim=0)
        Z_LV = torch.cat([ss_l, ss_v], dim=0)
        # 文本模态交互：全模态（文本+音频+视觉）+双模态（文本+音频、文本+视觉
        Z_LC = self.ln(self.cross_modal_attn_l(ss_l, Z_LAV, Z_LAV) +ss_l)#(t,s,s)#文本为查询（Q），全模态为键（K）/值（V）
        Z_Lf = self.ln(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)#：文本与音频、文本与视觉交互，结果相加（多粒度融合）
        Z_Lh = self.ln2(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D) # 前馈网络：增强文本特征表达，残差连接+层归一化
        
         # 音频模态交互（逻辑与文本一致：全模态+双模态）
        Z_ALV = torch.cat([ss_a, ss_l, ss_v], dim=0) #(L,B,D)
        Z_AL = torch.cat([ss_a, ss_l], dim=0)
        Z_AV = torch.cat([ss_a, ss_v], dim=0)
        Z_AC = self.ln(self.cross_modal_attn_a(ss_a, Z_ALV, Z_ALV) + ss_a)#(t,s,s)
        Z_Af = self.ln(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
        Z_Ah = self.ln2(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
        
        # 视觉模态交互（逻辑与文本一致：全模态+双模态）
        Z_VLA = torch.cat([ss_v, ss_l, ss_a], dim=0)
        Z_VL = torch.cat([ss_v, ss_l], dim=0)
        Z_VA = torch.cat([ss_v, ss_a], dim=0)
        Z_VC = self.ln(self.cross_modal_attn_v(ss_v, Z_VLA, Z_VLA) + ss_v)#(t,s,s)
        Z_Vf = self.ln(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
        Z_Vh = self.ln2(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)

        ###Structure 3 -- Hybrid-Attention Transformer跨模态 / 自注意力与预测，MulT核心逻辑
        # 文本模态：结合音频、视觉跨模态特征，拼接后自注意力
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

    
        #Structure 4 -- fusion多模态融合与单模态预测（与教师模型一致，确保知识蒸馏兼容）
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
        if self.return_recovery_features:
            def temporal_stats_pool(x):
                return torch.cat(
                    [
                        x.mean(dim=1),
                        x.std(dim=1, unbiased=False),
                        x.max(dim=1).values,
                    ],
                    dim=-1,
                )

            res["gt_t"] = temporal_stats_pool(proj_x_l)
            res["gt_a"] = temporal_stats_pool(proj_x_a)
            res["gt_v"] = temporal_stats_pool(proj_x_v)
            res["rec_t"] = temporal_stats_pool(ss_l.transpose(0, 1))
            res["rec_a"] = temporal_stats_pool(ss_a.transpose(0, 1))
            res["rec_v"] = temporal_stats_pool(ss_v.transpose(0, 1))
        return res


#视觉 / 音频 LSTM 编码器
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

#前馈网络（增强特征表达）    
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

#位置编码（时序信息补充）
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

#“1D 卷积 + 激活函数” 模块，用于模态特征转换（如文本→音频）和生成特征对齐（如生成文本适配原始长度）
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

#MFF 模态特征过滤器（噪声去除）
#通过门控机制动态调整特征权重（如文本中情感词权重趋近 1，停用词权重趋近 0）   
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
