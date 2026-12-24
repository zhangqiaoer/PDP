# self supervised multimodal multi-task learning network

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import math

from models.subNets.BertTextEncoder import BertTextEncoder
from models.subNets.transformers_encoder.transformer import TransformerEncoder 
from transformers import RobertaModel, Data2VecAudioModel, AutoModel
from config.paths import pretrained_dir

__all__ = ['MMModel_03_VA']
'''
teacher model : 加上Video_model得到mosi-VA.pth
'''

class MMModel_03_VA(nn.Module):
    def __init__(self, args):
        super(MMModel_03_VA, self).__init__()
        #len-dim mosi(96,299,500) (1024,768,20); mosei(96,299,500) mosei(1024,768,35); sims(64,299,55) (768,768,709);
        self.aligned = args.need_data_aligned
        
        # if args.datasetName == 'sims':
        #     # load text pre-trained model
        #     # load audio pre-trained model
        #     self.tlen_original, self.alen_original, self.vlen_original = (64,299,55)
        #     self.text_dim_original, self.audio_dim_original, self.video_dim_original = (768,768,709)
        
        # if args.datasetName == 'mosei':
        #     self.tlen_original, self.alen_original, self.vlen_original = (96,299,500)
        #     self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,35)
        
        ### MOSI
        self.tlen_original, self.alen_original, self.vlen_original = (96,299,500) # args.seq_lens #mosi:(50,375,500) mosei:(50, 375,500)
        self.text_dim_original, self.audio_dim_original, self.video_dim_original = (1024,768,20)# args.feature_dims #768,5, 20
        self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 
        self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio
        self.video_model = AuViSubNet(self.video_dim_original, 64, 64, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)

        ### 0- Text Bert 
        # self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)
        # text_in, audio_in, video_in = args.feature_dims #768,5, 20
        self.prompt_length = args.prompt_length #16
        #args.prompt_dim = 30
        self.prompt_dim = 64 #128-->64
        
        ### 1-Align
        self.tlen, self.alen, self.vlen = 64, 64, 64
        # feature filter
        self.text_filter = ModalFeatureFilter(self.text_dim_original)
        self.audio_filter = ModalFeatureFilter(self.audio_dim_original)
        self.vedio_filter = ModalFeatureFilter(64) #self.video_dim_original
        
        # # Linear layers for Modality Dimension Compression
        # self.text_proj =  nn.Linear(self.text_dim_original, self.prompt_dim)  # Text: [32, 50, 768] -> [32, 50, embed_dim]
        # self.audio_proj = nn.Linear(self.audio_dim_original,self.prompt_dim)  # Audio: [32, 375, 5] -> [32, 375, embed_dim]
        # self.video_proj = nn.Linear(self.video_dim_original, self.prompt_dim)  # Video: [32, 500, 20] -> [32, 500, embed_dim]

        # # Modality Length Align
        # self.text_pool = nn.Conv1d(self.tlen_original, self.tlen, kernel_size=1)  # Text: [32, 50, 128] -> [32, 64, 128]
        # self.audio_pool = nn.Conv1d(self.alen_original, self.alen, kernel_size=3, stride=1, padding=1)  # Audio: [32,375, 128] -> [32, 64, 128]
        # self.video_pool = nn.Conv1d(self.vlen_original, self.vlen, kernel_size=3, stride=1, padding=1)  # Video: [32,500,128] -> [32, 64, 128]
        
        self.text_dim_mlp = MLPLayer(self.text_dim_original, self.prompt_dim)
        self.audio_dim_mlp = MLPLayer(self.audio_dim_original, self.prompt_dim)
        # self.video_dim_mlp = MLPLayer(self.video_dim_original, self.prompt_dim)
        self.video_dim_mlp = MLPLayer(64, self.prompt_dim)
        self.text_len_mlp = MLPLayer(self.tlen_original, self.tlen)
        self.audio_len_mlp = MLPLayer(self.alen_original, self.alen)
        self.video_len_mlp = MLPLayer(self.vlen_original, self.vlen)

        # 2. Crossmodal Attentions
        self.num_heads = args.num_heads
        self.layers = args.layers #5
        self.attn_dropout = args.attn_dropout
        self.relu_dropout = args.relu_dropout
        self.res_dropout = args.res_dropout
        self.embed_dropout = args.embed_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.attn_mask = args.attn_mask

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
        self.post_audio_layer_1 = nn.Linear(self.prompt_dim*3, args.post_audio_dim)# (64-->32)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 32-->32
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(self.prompt_dim*3, args.post_video_dim) # (64-->32)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)# 32 --> 32
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)

        #### Gene cross attention
        #layer_norm_eps=1e-5
        d_model = 64 #64
        self.posi_encoding_l = PositionalEncoding(d_model)
        self.posi_encoding_a = PositionalEncoding(d_model)
        self.posi_encoding_v = PositionalEncoding(d_model)
        self.ln_l1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_l2 = nn.LayerNorm(d_model, eps=1e-5) #每个模态有独立的 LayerNorm（ln_l, ln_a, ln_v*） → 模态彼此独立归一化，更稳定。
        self.ln_a1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_a2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_v1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_v2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn_l = FFN(d_model, d_model)
        self.ffn_a = FFN(d_model, d_model)
        self.ffn_v = FFN(d_model, d_model)
        self.cross_modal_attn_l = self.get_network(self_type="cross_model_atten") # l:K; generative modality
        self.cross_modal_attn_a = self.get_network(self_type="cross_model_atten") # a:K; generative modality
        self.cross_modal_attn_v = self.get_network(self_type="cross_model_atten") # v:K; generative modality
      
    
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
      
    def forward(self,text_inputs, text_mask, audio_inputs, audio_mask, 
                 vision_feature, vision_mask):
        # audio, audio_lengths = audio #(32,375,5)
        # video, video_lengths = video #(32,500,20)
        # text_raw = text #(32,3,50)
        # text_bert = self.text_model(text)#[32,50,768]

        #Text
        raw_output = self.text_model(text_inputs, text_mask, return_dict=True)        
        T_last_hidden_state = raw_output["last_hidden_state"] # [b,96,1024]
        text_bert =  T_last_hidden_state

        #Audio 
        audio_out = self.data2vec_model(audio_inputs, audio_mask, output_attentions=True)
        A_hidden_states = audio_out.last_hidden_state  # [b,299,768]
        audio = A_hidden_states

        #Vision
        # video = vision_feature # [b,500,20]
        video_lengths = torch.full((vision_feature.size(0),), 500)  # (b,)
        video_lengths = video_lengths.cpu().to(torch.int64)
        video, _  = self.video_model(vision_feature, video_lengths)#(b,500,20) --> (b,500,64)|(b,64)
 
        ###Structure 1 --> Align
        #1-1 enhance feature
        text_bert = self.text_filter(text_bert)
        audio = self.audio_filter(audio)
        video  = self.vedio_filter(video)

        # text_emb = self.text_proj(text_bert) #(B,50,64)
        # s_l = self.text_pool(text_emb) #(B,64,64)(B,L,D)
        # audio_emb = self.audio_proj(audio)
        # s_a = self.audio_pool(audio_emb) #(B,64,64)
        # video_emb = self.video_proj(video)
        # s_v = self.video_pool(video_emb) #(B,64,64)

        #1-2 align
        text_emb = self.text_dim_mlp(text_bert.transpose(1,2)).transpose(1, 2) #(B,L,D)(32,50,64)
        s_l =  self.text_len_mlp(text_emb) #(B,L,D)
        audio_emb = self.audio_dim_mlp(audio.transpose(1,2)).transpose(1,2)
        s_a =  self.audio_len_mlp(audio_emb) #(B,L,D)
        video_emb = self.video_dim_mlp(video.transpose(1,2)).transpose(1,2)
        s_v =  self.video_len_mlp(video_emb) #(B,L,D)

        proj_x_l = self.posi_encoding_l(s_l) 
        proj_x_a = self.posi_encoding_a(s_a)
        proj_x_v = self.posi_encoding_v(s_v) 

        ###Structure 2 -->Multi-grained Crossmodal Interaction Module
        Z_L = proj_x_l.permute(1, 0, 2) #(B,L,D)(32,64,64)-->(L,B,D)
        Z_A = proj_x_a.permute(1, 0, 2) #(B,L,D)-->(L,B,D)
        Z_V = proj_x_v.permute(1, 0, 2) #(B,L,D)-->(L,B,D)
        ##get Language Modality
        Z_LAV = torch.cat([Z_L, Z_A, Z_V], dim=0)
        Z_LA = torch.cat([Z_L, Z_A], dim=0)
        Z_LV = torch.cat([Z_L, Z_V], dim=0)
        Z_LC = self.ln_l1(self.cross_modal_attn_l(Z_L, Z_LAV, Z_LAV) + Z_L)#(t,s,s)
        Z_Lf = self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LA, Z_LA) + Z_LC) + self.ln_l2(self.cross_modal_attn_l(Z_LC, Z_LV, Z_LV) + Z_LC)
        Z_Lh = self.ln_l1(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)
        
        # Z_LA = torch.cat([Z_L, Z_A], dim=0)
        # Z_LV = torch.cat([Z_L, Z_V], dim=0)
        # Z_Lf = self.ln_l2(self.cross_modal_attn_l(Z_L, Z_LA, Z_LA) + Z_L) + self.ln_l2(self.cross_modal_attn_l(Z_L, Z_LV, Z_LV) + Z_L)
        # Z_Lh = self.ln_l1(self.ffn_l(Z_Lf)) + Z_Lf #(L,B,D)
        
        ##get Audio Modality
        Z_ALV = torch.cat([Z_A, Z_L, Z_V], dim=0)
        Z_AL = torch.cat([Z_A, Z_L], dim=0)
        Z_AV = torch.cat([Z_A, Z_V], dim=0)
        Z_AC = self.ln_a1(self.cross_modal_attn_a(Z_A, Z_ALV, Z_ALV) + Z_A)#(t,s,s)
        Z_Af = self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AL, Z_AL) + Z_AC) + self.ln_a2(self.cross_modal_attn_a(Z_AC, Z_AV, Z_AV) + Z_AC)
        Z_Ah = self.ln_a1(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
    
        # Z_AL = torch.cat([Z_A, Z_L], dim=0)
        # Z_AV = torch.cat([Z_A, Z_V], dim=0)
        # Z_Af = self.ln_a2(self.cross_modal_attn_a(Z_A, Z_AL, Z_AL) + Z_A) + self.ln_a2(self.cross_modal_attn_a(Z_A, Z_AV, Z_AV) + Z_A)
        # Z_Ah = self.ln_a1(self.ffn_a(Z_Af)) + Z_Af #(L,B,D)
        
        ##get Video Modality
        Z_VLA = torch.cat([Z_V, Z_L, Z_A], dim=0)
        Z_VL = torch.cat([Z_V, Z_L], dim=0)
        Z_VA = torch.cat([Z_V, Z_A], dim=0)
        Z_VC = self.ln_v1(self.cross_modal_attn_v(Z_V, Z_VLA, Z_VLA) + Z_V)#(t,s,s)
        Z_Vf = self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VL, Z_VL) + Z_VC) + self.ln_v2(self.cross_modal_attn_v(Z_VC, Z_VA, Z_VA) + Z_VC)
        Z_Vh = self.ln_v1(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
        
        # Z_VL = torch.cat([Z_V, Z_L], dim=0)
        # Z_VA = torch.cat([Z_V, Z_A], dim=0)
        # Z_Vf = self.ln_v2(self.cross_modal_attn_v(Z_V, Z_VL, Z_VL) + Z_V) + self.ln_v2(self.cross_modal_attn_v(Z_V, Z_VA, Z_VA) + Z_V)
        # Z_Vh = self.ln_v1(self.ffn_v(Z_Vf)) + Z_Vf #(L,B,D)
        

        Z_Lh_copy = Z_Lh
        Z_Ah_copy = Z_Ah
        Z_Vh_copy = Z_Vh

        ##Structure 3.2 -- Cross and Self Attention
        h_l_with_as = self.trans_l_with_a(Z_Lh, Z_Ah, Z_Ah)#(50,32,30)
        h_l_with_vs = self.trans_l_with_v(Z_Lh, Z_Vh, Z_Vh)#(50,32,30)
        h_ls = torch.cat([h_l_with_as, h_l_with_vs, Z_Lh], dim=2)#(50,32,90)
        h_ls = self.trans_l_mem(h_ls)#(50,32,90)
        if type(h_ls) == tuple:
            h_ls = h_ls[0]
        last_h_l = last_hs = h_ls[-1] #(32,90) (B,3*64)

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
  
        #Structure 4 -- fusion
        fusion_h = torch.cat([last_h_l, last_h_a, last_h_v], dim=-1)#(32,192) 
        fusion_h = self.post_fusion_dropout(fusion_h)
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False) #(B,128) *6
        # text
        text_h = self.post_text_dropout(last_h_l)# last_h_l
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False) #*2
        # audio
        audio_h = self.post_audio_dropout(last_h_a) # last_h_a
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False) #*2
        # vision
        video_h = self.post_video_dropout(last_h_v) #last_h_v
        video_h = F.relu(self.post_video_layer_1(video_h), inplace=False) #*2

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
            'Z_LH': Z_Lh_copy,
            'Z_AH': Z_Ah_copy,
            'Z_VH': Z_Vh_copy,
        }
        return res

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
        encoding = torch.zeros(max_len, d_model)
        positions = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        encoding[:, 0::2] = torch.sin(positions * div_term)
        encoding[:, 1::2] = torch.cos(positions * div_term)
        encoding = encoding.unsqueeze(0)
        self.register_buffer('encoding', encoding)  # 不参与梯度更新
        # self.encoding = self.encoding.cuda()
        
    def forward(self, x):
        # encoding = self.encoding.to(x.device)
        return x + self.encoding[:, :x.size(1)]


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
        padded_output, _ = pad_packed_sequence(output, batch_first=True)  # shape: (batch_size, seq_len, hidden_size)
    
        h = self.dropout(final_states[0].squeeze())
        y_1 = self.linear_1(h)
        y_2 = self.linear_1(padded_output) #(32,80,30)
        return   y_2 ,y_1
