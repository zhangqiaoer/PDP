# self supervised multimodal multi-task learning network

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import math

from models.subNets.BertTextEncoder import BertTextEncoder
from models.subNets.transformers_encoder.transformer import TransformerEncoder 
from transformers import RobertaModel, Data2VecAudioModel
from config.paths import pretrained_dir

__all__ = ['MMModel_03_MPLMM']
'''
MOSI

teacher model : 去掉Video_model得到mosi-T.pth; 加上Video_model得到mosi-TV.pth
'''

class MMModel_03_MPLMM(nn.Module):
    def __init__(self, args):
        super(MMModel_03_MPLMM, self).__init__()
        #各数据集的模态时序长度与特征维度配置（实验覆盖MOSI/MOSEI/CH-SIMS）
        #len-dim mosi(96,299,500) (1024,768,20); mosei(96,299,500) mosei(1024,768,35); sims(64,299,55) (768,768,709);
        self.aligned = args.need_data_aligned
        self.return_recovery_features = getattr(args, "return_recovery_features", False)
        
        # if args.datasetName == 'sims':
        #     # load text pre-trained model # 加载中文文本预训练模型（如中文RoBERTa）
        #     # load audio pre-trained model# 加载中文音频预训练模型（如中文HuBERT）
        #     self.tlen_original, self.alen_original, self.vlen_original = (64,299,55)
        #     self.text_dim_original, self.audio_dim_original, self.video_dim_original = (768,768,709)
        
        if args.datasetName == 'mosei': # CMU-MOSEI数据集配置（英文，更大规模）
            self.tlen_original, self.alen_original, self.vlen_original = (96,299,500) # mosi:(96,299,500)
            self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,35) # mosi (1024,768,20)
            self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 
            self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio
            if getattr(args, 'freeze_pretrained_encoders', False):
                for p in self.text_model.parameters():
                    p.requires_grad = False
                for p in self.data2vec_model.parameters():
                    p.requires_grad = False
        
        # ### MOSI
        # self.tlen_original, self.alen_original, self.vlen_original = (96,299,500)# 原始时序长度 # args.seq_lens #mosi:(50,375,500/50) mosei:(50, 375,500)
        # self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,20) # 原始特征维度# args.feature_dims #768,5, 20
        # self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 
        # self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio
        #  # 视觉编码器：自定义AuViSubNet（基于LSTM的视觉特征提取，适配面部动作单元（AU）特征）
        self.video_model = AuViSubNet(self.video_dim_original, 64, 64, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)

        ### 0- Text Bert 文本BERT编码器（注释：备用方案，默认使用RoBERTa）
        # self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)
        # text_in, audio_in, video_in = args.feature_dims #768,5, 20
        self.prompt_length = args.prompt_length #16
        #args.prompt_dim = 30
        self.prompt_dim = 64 #128-->64
        
        ### 1-Align# 1- 模态对齐配置（统一三模态时序长度与特征维度）
        self.tlen, self.alen, self.vlen = 64, 64, 64
        # feature filter# 模态特征过滤器（MFF）：去除模态特征中的噪声，保留有效情感信息（模态预处理关键组件）
        self.text_filter = ModalFeatureFilter(self.text_dim_original)
        self.audio_filter = ModalFeatureFilter(self.audio_dim_original)
        self.vedio_filter = ModalFeatureFilter(64) #self.video_dim_original
        # self.vedio_filter = ModalFeatureFilter(self.video_dim_original)

        #备用特征压缩与对齐方案（线性层+1D卷积，未采用，优先MLP）
        # # Linear layers for Modality Dimension Compression
        # self.text_proj =  nn.Linear(self.text_dim_original, self.prompt_dim)  # Text: [32, 50, 768] -> [32, 50, embed_dim]
        # self.audio_proj = nn.Linear(self.audio_dim_original,self.prompt_dim)  # Audio: [32, 375, 5] -> [32, 375, embed_dim]
        # self.video_proj = nn.Linear(self.video_dim_original, self.prompt_dim)  # Video: [32, 500, 20] -> [32, 500, embed_dim]

        # # Modality Length Align
        # self.text_pool = nn.Conv1d(self.tlen_original, self.tlen, kernel_size=1)  # Text: [32, 50, 128] -> [32, 64, 128]
        # self.audio_pool = nn.Conv1d(self.alen_original, self.alen, kernel_size=3, stride=1, padding=1)  # Audio: [32,375, 128] -> [32, 64, 128]
        # self.video_pool = nn.Conv1d(self.vlen_original, self.vlen, kernel_size=3, stride=1, padding=1)  # Video: [32,500,128] -> [32, 64, 128]
        
        #MLP层实现特征维度压缩与时序长度对齐（参数更少，泛化性更强）
        self.text_dim_mlp = MLPLayer(self.text_dim_original, self.prompt_dim)
        self.audio_dim_mlp = MLPLayer(self.audio_dim_original, self.prompt_dim)
        #self.video_dim_mlp = MLPLayer(self.video_dim_original, self.prompt_dim)
        self.video_dim_mlp = MLPLayer(64, self.prompt_dim)
        self.text_len_mlp = MLPLayer(self.tlen_original, self.tlen)
        self.audio_len_mlp = MLPLayer(self.alen_original, self.alen)
        self.video_len_mlp = MLPLayer(self.vlen_original, self.vlen)

        # 2. Crossmodal Attentions# 2. 跨模态注意力配置（建模模态间依赖，如文本-音频、文本-视觉）
        self.num_heads = args.num_heads# 注意力头数
        self.layers = args.layers #5# Transformer编码器层数
        self.attn_dropout = args.attn_dropout
        self.relu_dropout = args.relu_dropout
        self.res_dropout = args.res_dropout
        self.embed_dropout = args.embed_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.attn_mask = args.attn_mask

         # 跨模态注意力层（6组，覆盖所有模态两两交互）
        self.trans_l_with_a = self.get_network(self_type="la")
        self.trans_l_with_v = self.get_network(self_type="lv")

        self.trans_a_with_l = self.get_network(self_type="al")
        self.trans_a_with_v = self.get_network(self_type="av")

        self.trans_v_with_l = self.get_network(self_type="vl")
        self.trans_v_with_a = self.get_network(self_type="va")

        # 3. Self Attentions (Could be replaced by LSTMs, GRUs, etc.)# 3. 自注意力层（3组，建模单模态内部时序依赖）
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3)
        
        # 4-fusion# 4- 预测头：多模态融合预测与单模态预测（用于评估模态贡献与融合效果）
        # the post_fusion layers模态融合预测头（基于三模态拼接特征）
        #“多粒度特征融合” 的体现 —— 融合原始特征与跨模态交互特征
        #首先将三个模态（文本、音频、视觉）的特征拼接起来，然后通过几层线性变换来进行融合，最后输出一个情感得分（回归任务）。
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)#(768+32+16 --> 128) (32+32+32-->128) 融合层dropout
        self.post_fusion_layer_1 = nn.Linear(self.prompt_dim*9, args.post_fusion_dim)# 输入：9×64=576（文本3×64+音频3×64+视觉3×64）
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)#128-->128# 隐藏层（如128→128）
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1) # 输出层（情感得分，回归任务）

        # the classify layer for text# 文本单模态预测头（评估文本模态独立贡献）
        #针对文本的单模态预测的全连接层。首先对文本特征进行变换，然后输出情感得分。
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(self.prompt_dim*3, args.post_text_dim) # (64-->64)
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim) # 64 --> 64
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio # 音频单模态预测头（评估音频模态独立贡献）
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(self.prompt_dim*3, args.post_audio_dim)# (64-->32)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 32-->32
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video # 视觉单模态预测头（评估视觉模态独立贡献）
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(self.prompt_dim*3, args.post_video_dim) # (64-->32)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)# 32 --> 32
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)

        #### Gene cross attention跨模态注意力增强（用于提示引导的模态交互）
        #layer_norm_eps=1e-5
        d_model = 64 #64# 特征维度（与prompt_dim一致）
        self.posi_encoding = PositionalEncoding(d_model)# 位置编码（为对齐后的特征添加时序信息）
        self.ln = nn.LayerNorm(d_model, eps=1e-5)# 层归一化（稳定训练）
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5) # 第二层归一化
        self.ffn_l = FFN(d_model, d_model)  # 文本前馈网络（增强特征表达）
        self.ffn_a = FFN(d_model, d_model)   #所有模态共享 LayerNorm（ln / ln2） → 模态之间归一化耦合，特征分布被混在一起。
        self.ffn_v = FFN(d_model, d_model)
        # 提示引导的跨模态注意力层（用于生成模态与目标模态的交互）
        self.cross_modal_attn_l = self.get_network(self_type="cross_model_atten") # l:K; generative modality# 文本为键（K）的跨模态注意力
        self.cross_modal_attn_a = self.get_network(self_type="cross_model_atten") # a:K; generative modality
        self.cross_modal_attn_v = self.get_network(self_type="cross_model_atten") # v:K; generative modality# 视觉为键的跨模态注意力
      
      #生成 Transformer 编码器
    def get_network(self, self_type="l", layers=-1):
        if self_type in ["l", "al", "vl"]:
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout
        elif self_type in ["a", "la", "va"]:#音频相关
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout_a
        elif self_type in ["v", "lv", "av"]:
            embed_dim, attn_dropout = self.prompt_dim, self.attn_dropout_v
        elif self_type == "l_mem":# 文本自注意力（输入为3×prompt_dim，拼接原始+跨模态特征）
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout
        elif self_type == "a_mem":
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout_a
        elif self_type == "v_mem":
            embed_dim, attn_dropout = self.prompt_dim*3, self.attn_dropout_v
        elif self_type == "cross_model_atten":# 跨模态注意力（提示引导）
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
      
    #完整模型流程（特征提取→对齐→交互→预测）
    def forward(self,text_inputs, text_mask, audio_inputs, audio_mask, 
                 vision_feature, vision_mask):
        # audio, audio_lengths = audio #(32,375,5)
        # video, video_lengths = video #(32,500,20)
        # text_raw = text #(32,3,50)
        # text_bert = self.text_model(text)#[32,50,768]

        #Text# 1. 文本特征提取（RoBERTa编码）
        raw_output = self.text_model(text_inputs, text_mask, return_dict=True) 
        T_last_hidden_state = raw_output["last_hidden_state"] # [b,96,1024]# 输出形状：[batch_size, 96, 1024]（批量，文本长度，特征维度）       
        text_bert =  T_last_hidden_state# 文本原始特征（用于后续过滤与对齐）

        #Audio # 2. 音频特征提取（Data2Vec-Audio编码）
        audio_out = self.data2vec_model(audio_inputs, audio_mask, output_attentions=True)
        A_hidden_states = audio_out.last_hidden_state  # [b,299,768]
        audio = A_hidden_states

        #Vision # 3. 视觉特征提取（AuViSubNet编码，基于LSTM）
        # video = vision_feature # [b,500,20]
        video_lengths = torch.full((vision_feature.size(0),), 500)  # (b,) 500/50 # 生成视觉帧长度（批量大小，值为500，MOSI视觉固定长度）
        video_lengths = video_lengths.cpu().to(torch.int64)# 转为CPU上的int64类型（适配pack_padded_sequence）
        video, _  = self.video_model(vision_feature, video_lengths)#(b,500,20) --> (b,500,64)|(b,64)
 
        ###Structure 1 --> Align
        #1-1 enhance feature
         ### 结构1：模态特征过滤与对齐（统一维度与时序长度）
        # 1-1 特征过滤：去除噪声，保留有效情感信息（调用ModalFeatureFilter）
        text_bert = self.text_filter(text_bert)
        audio = self.audio_filter(audio)
        video  = self.vedio_filter(video)

        # text_emb = self.text_proj(text_bert) #(B,50,64)备用对齐方案（线性层+1D卷积，未采用）
        # s_l = self.text_pool(text_emb) #(B,64,64)(B,L,D)
        # audio_emb = self.audio_proj(audio)
        # s_a = self.audio_pool(audio_emb) #(B,64,64)
        # video_emb = self.video_proj(video)
        # s_v = self.video_pool(video_emb) #(B,64,64)

        #1-2 align
        # 1-2 特征对齐（MLP层实现维度压缩与时序长度统一）
        # 文本对齐：先转置（[B,L,D]→[B,D,L]）适配1D卷积，MLP压缩维度（1024→64），再转置回原格式
        text_emb = self.text_dim_mlp(text_bert.transpose(1,2)).transpose(1, 2)  # [B,96,1024]→[B,96,64]
        s_l =  self.text_len_mlp(text_emb) #(B,L,D) # MLP对齐时序长度（96→64），输出[B,64,64]
        # 音频对齐：同理，维度768→64，时序299→64
        audio_emb = self.audio_dim_mlp(audio.transpose(1,2)).transpose(1,2)
        s_a =  self.audio_len_mlp(audio_emb) #(B,L,D)
        # 视觉对齐：维度64→64，时序500→64
        video_emb = self.video_dim_mlp(video.transpose(1,2)).transpose(1,2)
        s_v =  self.video_len_mlp(video_emb) #(B,L,D)
       
       # 添加位置编码：为对齐后的特征补充时序信息（Transformer必需）
        proj_x_l = self.posi_encoding(s_l) 
        proj_x_a = self.posi_encoding(s_a)
        proj_x_v = self.posi_encoding(s_v) 

#提出的 MCIM 模块通过 “全模态（3 模态）+ 双模态（2 模态）” 交互，
# 捕捉不同粒度的跨模态依赖（如全模态交互建模文本 - 音频 - 视觉三方关联，双模态交互细化两两关联）
        ### 结构2：多粒度跨模态交互模块（MCIM，关键组件）
        ###Structure 2 -->Multi-grained Crossmodal Interaction Module
        Z_L = proj_x_l.permute(1, 0, 2) #(B,L,D)(32,64,64)-->(L,B,D)（适配TransformerEncoder输入，时序长度优先）
        Z_A = proj_x_a.permute(1, 0, 2) #(B,L,D)-->(L,B,D)
        Z_V = proj_x_v.permute(1, 0, 2) #(B,L,D)-->(L,B,D)
        ##get Language Modality## 文本模态多粒度交互（结合全模态、双模态信息）
        Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)# 拼接全模态：[64+64+64, B, 64] = [192, B, 64]
        Z_LA = torch.cat([Z_L, Z_A], dim=0)# 拼接文本+音频：[128, B, 64]
        Z_LV = torch.cat([Z_L, Z_V], dim=0) # 拼接文本+视觉：[128, B, 64]

         # 全模态交互：文本为查询（Q），全模态为键（K）/值（V），残差连接+层归一化
        Z_LC = self.ln(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
        
         # 双模态交互：文本与音频、文本与视觉交互，结果相加（多粒度融合）
        Z_Lf = self.ln(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
       
        # 前馈网络：增强文本特征表达，残差连接+层归一化
        Z_Lh = self.ln2(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D) # 输出：[64, B, 64]
        # Z_VA = torch.cat([Z_V, Z_A], dim=0)
        # Z_AV = torch.cat([Z_A, Z_V], dim=0)
        # Z_Lf = self.ln(self.cross_modal_attn_l(Z_L, Z_VA, Z_VA) + Z_L) + self.ln(self.cross_modal_attn_l(Z_L, Z_AV, Z_AV) + Z_L)
        # Z_Lh = self.ln2(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)
        
        ##get Audio Modality ## 音频模态多粒度交互（逻辑与文本一致）
        Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0)
        Z_AL = torch.cat([Z_A, Z_L], dim=0)
        Z_AV = torch.cat([Z_A, Z_V], dim=0)
        Z_AC = self.ln(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
        Z_Af = self.ln(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
        Z_Ah = self.ln2(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
        
        # Z_LV = torch.cat([Z_L, Z_V], dim=0)
        # Z_VL = torch.cat([Z_V, Z_L], dim=0)
        # Z_Af = self.ln(self.cross_modal_attn_a(Z_A, Z_LV, Z_LV) + Z_A) + self.ln(self.cross_modal_attn_a(Z_A, Z_VL, Z_VL) + Z_A)
        # Z_Ah = self.ln2(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
    
        ##get Video Modality## 视觉模态多粒度交互（逻辑与文本一致）
        Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
        Z_VL = torch.cat([Z_V, Z_L], dim=0)
        Z_VA = torch.cat([Z_V, Z_A], dim=0)
        Z_VC = self.ln(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
        Z_Vf = self.ln(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
        Z_Vh = self.ln2(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
        
        # Z_LA = torch.cat([Z_L, Z_A], dim=0)
        # Z_AL = torch.cat([Z_A, Z_L], dim=0)
        # Z_Vf = self.ln(self.cross_modal_attn_v(Z_V,  Z_LA,  Z_LA) + Z_V) + self.ln(self.cross_modal_attn_v(Z_V, Z_AL, Z_AL) + Z_V)
        # Z_Vh = self.ln2(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
        
        # Z_Lh = Z_L
        # Z_Ah = Z_A
        # Z_Vh = Z_V


        ##Structure 3.2 -- Cross and Self Attention
        ## 结构3.2：跨模态与自注意力（进一步细化特征，MulT核心逻辑）
        # # 文本模态：结合音频、视觉跨模态特征，拼接后自注意力
        h_l_with_as = self.trans_l_with_a(Z_Lh, Z_Ah, Z_Ah)#(50,32,30)
        h_l_with_vs = self.trans_l_with_v(Z_Lh, Z_Vh, Z_Vh)#(50,32,30)# 文本-视觉跨模态注意力：[64, B, 64]
        h_ls = torch.cat([Z_Lh, h_l_with_as, h_l_with_vs], dim=2)#(50,32,90)# 拼接：[64, B, 64×3=192]
        h_ls = self.trans_l_mem(h_ls)#(50,32,90)# 文本自注意力：[64, B, 192]（3层Transformer）
        if type(h_ls) == tuple:
            h_ls = h_ls[0]
        last_h_l = last_hs = h_ls[-1] #(32,90) (B,3*64)# 取时序最后一步特征：[B, 192]（文本最终特征）

        # # 音频模态：结合文本、视觉跨模态特征，拼接后自注意力（逻辑与文本一致）
        h_a_with_ls = self.trans_a_with_l(Z_Ah, Z_Lh, Z_Lh)
        h_a_with_vs = self.trans_a_with_v(Z_Ah, Z_Vh, Z_Vh)
        h_as = torch.cat([Z_Ah,h_a_with_ls, h_a_with_vs], dim=2)
        h_as = self.trans_a_mem(h_as)#(50,32,60)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = last_hs = h_as[-1]#(32,60)

         # 视觉模态：结合文本、音频跨模态特征，拼接后自注意力（逻辑与文本一致）
        h_v_with_ls = self.trans_v_with_l(Z_Vh, Z_Lh, Z_Lh)
        h_v_with_as = self.trans_v_with_a(Z_Vh, Z_Ah, Z_Ah)
        h_vs = torch.cat([Z_Vh, h_v_with_ls, h_v_with_as], dim=2)
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = last_hs = h_vs[-1]#(32,60)
  
        #Structure 4 -- fusion
        # # 结构4：多模态融合与单模态预测（最终预测环节）
        # 多模态融合特征：拼接三模态最终特征（[B,192]×3→[B,576]）
        fusion_h = torch.cat([last_h_l, last_h_a, last_h_v], dim=-1)#(32,192) #在最后一个维度（特征维度）上进行拼接。
        fusion_h = self.post_fusion_dropout(fusion_h)  #在拼接后的特征上应用Dropout，随机丢弃一部分神经元，以防止过拟合。
         # 多模态预测：3层线性层（576→post_fusion_dim→post_fusion_dim→1）
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False) #(B,128) *6 #对上一步融合后的特征进行第一次线性变换，将维度从576变换为post_fusion_dim（假设为128）。然后通过ReLU激活函数进行非线性激活。
        # text # 文本单模态预测：基于文本最终特征（[B,192]）
        text_h = self.post_text_dropout(last_h_l)# last_h_l
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False) #*2
        # audio
        audio_h = self.post_audio_dropout(last_h_a) # last_h_a
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False) #*2
        # vision
        video_h = self.post_video_dropout(last_h_v) #last_h_v
        video_h = F.relu(self.post_video_layer_1(video_h), inplace=False) #*2

        # classifier-fusion# 多模态融合最终预测（情感得分）
        x_f = F.relu(self.post_fusion_layer_2(fusion_h), inplace=False)#通过第二层线性变换（post_fusion_layer_2），将特征从post_fusion_dim维度再次变换为post_fusion_dim（128→128）。
        output_fusion = self.post_fusion_layer_3(x_f)#最后一层线性层（post_fusion_layer_3）将特征映射到一个单一的输出值，表示情感得分，作为回归任务的输出。

        # classifier-text
        x_t = F.relu(self.post_text_layer_2(text_h), inplace=False)
        output_text = self.post_text_layer_3(x_t)

        # classifier-audio
        x_a = F.relu(self.post_audio_layer_2(audio_h), inplace=False)
        output_audio = self.post_audio_layer_3(x_a)

        # classifier-vision
        x_v = F.relu(self.post_video_layer_2(video_h), inplace=False)
        output_video = self.post_video_layer_3(x_v)
        # 整理输出结果（多模态+单模态预测，及各模态特征，用于后续分析）
        res = {
            'M': output_fusion, 
            'T': output_text,
            'A': output_audio,
            'V': output_video,
            'Feature_t': text_h,
            'Feature_a': audio_h,
            'Feature_v': video_h,
            'Feature_f': fusion_h,# 多模态融合中间特征
        }
        if self.return_recovery_features:
            res["gt_t"] = proj_x_l.mean(dim=1)
            res["gt_a"] = proj_x_a.mean(dim=1)
            res["gt_v"] = proj_x_v.mean(dim=1)
            res["rec_t"] = res["gt_t"]
            res["rec_a"] = res["gt_a"]
            res["rec_v"] = res["gt_v"]
        return res

#前馈网络（增强特征表达）
class FFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff) # 升维：d_model→d_ff（d_model=d_ff=64）
        self.dropout = nn.Dropout(0.1) # 0.1 # dropout（0.1，减少过拟合）
        self.linear2 = nn.Linear(d_ff, d_model)# 降维：d_ff→d_model
        self.dropout2 = nn.Dropout(0.1) #0.1# 第二层dropout
    def forward(self, x):# 前向传播：升维→ReLU→dropout→降维→dropout
        x = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.dropout2(x)

#位置编码（时序信息补充）
class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
         # 初始化位置编码矩阵：[max_len, d_model]（max_len=5000，覆盖所有时序长度）
        self.encoding = torch.zeros(max_len, d_model)
        positions = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # 位置索引：[max_len, 1]
        # 频率因子：按指数衰减，确保不同位置编码差异显著（Transformer原始公式）
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
         # 偶数维度用正弦，奇数维度用余弦（标准位置编码）
        self.encoding[:, 0::2] = torch.sin(positions * div_term)
        self.encoding[:, 1::2] = torch.cos(positions * div_term)
        self.encoding = self.encoding.unsqueeze(0)# 扩展批量维度：[1, max_len, d_model]
        # self.encoding = self.encoding.cuda()
        
    def forward(self, x):
         # 适配输入设备（CPU/GPU），添加位置编码（x + 编码，不改变x形状）
        encoding = self.encoding.to(x.device)
        return x + encoding[:, :x.size(1)] # 截取与x时序长度匹配的编码

#MFF 模态特征过滤器（噪声去除）
#通过门控机制动态调整特征权重（如文本中情感词权重趋近 1，停用词权重趋近 0）
class ModalFeatureFilter(nn.Module):
    def __init__(self, feature_dim):
        """
        MFF 模态特征过滤器，用于选择最有用的信息并去除低层次噪声特征。
        :param feature_dim: 模态特征维度
        """
        super(ModalFeatureFilter, self).__init__()
        
        #  线性变换：生成门控信号的logits
        self.W_l = nn.Linear(feature_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)  # 层归一化（稳定门控信号）

    def forward(self, H_v):#(B,L,D)# 输入：[batch_size, seq_len, feature_dim]（如[B,96,1024]）
        # 计算 gating 信号的 logits (θ_v)
         # 步骤1：全局平均池化，生成模态级全局特征（[B, seq_len, D]→[B, D]）
        avg_pooled = torch.mean(H_v, dim=1)  # (batch_size, feature_dim)
          # 步骤2：线性变换+LeakyReLU，生成门控logits（θ_v）
        theta_v = F.leaky_relu(self.W_l(avg_pooled))  # (batch_size, feature_dim)
    
        # 计算 gating 概率 z_v
        # 步骤3：sigmoid+层归一化，生成门控概率（z_v），扩展时序维度（[B,D]→[B,1,D]）
        z_v = torch.sigmoid(self.norm(theta_v)).unsqueeze(1) # (batch_size, 1, feature_dim)
        
        # 计算最终的 gating 视觉特征 V_gate
         # 步骤4：门控加权特征（有效特征保留，噪声特征抑制）
        V_gate = z_v * H_v  # (batch_size, seq_len, feature_dim)
        
        return V_gate
    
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

#视觉 / 音频 LSTM 编码器（时序建模）
class AuViSubNet(nn.Module):
    def __init__(self, in_size, hidden_size, out_size, num_layers=1, dropout=0.2, bidirectional=False):
        # '''
        # Args:
        #     in_size: 输入维度（如视觉20维AU特征）
        #     hidden_size: LSTM隐藏层维度
        #     num_layers: LSTM层数
        #     dropout: dropout概率
        #     bidirectional: 是否双向LSTM（默认False，减少计算）
        # Output:
        #     (return value in forward) 时序特征（[B, seq_len, out_size]）与全局特征（[B, out_size]）
        # '''
        super(AuViSubNet, self).__init__()
        # LSTM层：处理时序特征（batch_first=True，输入[B, seq_len, in_size]）
        self.rnn = nn.LSTM(in_size, hidden_size, num_layers=num_layers, dropout=dropout, bidirectional=bidirectional, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.linear_1 = nn.Linear(hidden_size, out_size)# 线性层：隐藏层→输出维度

    def forward(self, x, lengths):
        '''
        x: (batch_size, sequence_len, in_size)
        '''
         # 打包时序特征（忽略填充，提升LSTM效率）
        packed_sequence = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
         # LSTM前向传播：输出（打包的时序特征），最终状态（隐藏层+细胞状态）
        output, final_states = self.rnn(packed_sequence)#[0]:(1,32,32) [1]:(1,32,32)
        # 解包时序特征：恢复为[B, seq_len, hidden_size]
        padded_output, _ = pad_packed_sequence(output, batch_first=True)  # shape: (batch_size, seq_len, hidden_size)
    
        # 全局特征：LSTM最终隐藏层→dropout→线性变换（[B, hidden_size]→[B, out_size]）
        h = self.dropout(final_states[0].squeeze())
        y_1 = self.linear_1(h)
        # 时序特征：解包输出→线性变换（[B, seq_len, hidden_size]→[B, seq_len, out_size]）
        y_2 = self.linear_1(padded_output) #(32,80,30)
        return   y_2 ,y_1# 返回时序特征与全局特征
