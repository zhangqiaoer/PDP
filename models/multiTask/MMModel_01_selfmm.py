# self supervised multimodal multi-task learning network
## 自监督多模态多任务学习网络（改进版，增加自监督任务）

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from models.subNets.BertTextEncoder import BertTextEncoder
from models.subNets.transformers_encoder.transformer import TransformerEncoder 

__all__ = ['MMModel_01_selfmm']# 定义模块导出的类


class MMModel_01_selfmm(nn.Module):
    def __init__(self, args):
        super(MMModel_01_selfmm, self).__init__()
        self.aligned = args.need_data_aligned#是否需要数据对齐
        self.tlen_original, self.alen_original, self.vlen_original = args.seq_lens #mosi:(50,375,500) mosei:(50, 500, 375)
        self.text_dim_original, self.audio_dim_original, self.video_dim_original = args.feature_dims #768,5, 20
       
        #1- text audio vision subnets # 子网络（处理单模态特征，输出30维特征）
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)
        # text_in, audio_in, video_in = args.feature_dims #768,5, 20
        self.prompt_length = args.prompt_length #16
        #args.prompt_dim = 30
        self.prompt_dim = 64 #128-->64
        text_in, audio_in, video_in = self.prompt_dim,self.prompt_dim,self.prompt_dim #128--128,128-->64, 128-->64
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
        
        ###3-Align
        self.tlen, self.alen, self.vlen = 64, 64, 64
        # Linear layers for Modality Dimension Compression
        self.text_proj =  nn.Linear(self.text_dim_original, self.prompt_dim)  # Text: [32, 50, 768] -> [32, 50, embed_dim]
        self.audio_proj = nn.Linear(self.audio_dim_original,self.prompt_dim)  # Audio: [32, 375, 5] -> [32, 375, embed_dim]
        self.video_proj = nn.Linear(self.video_dim_original, self.prompt_dim)  # Video: [32, 500, 20] -> [32, 500, embed_dim]
        # Modality Length Align
        self.text_pool = nn.Conv1d(self.tlen_original, self.tlen, kernel_size=1)  # Text: [32, 50, 128] -> [32, 64, 128]
        self.audio_pool = nn.Conv1d(self.alen_original, self.alen, kernel_size=3, stride=1, padding=1)  # Audio: [32,375, 128] -> [32, 64, 128]
        self.video_pool = nn.Conv1d(self.vlen_original, self.vlen, kernel_size=3, stride=1, padding=1)  # Video: [32,500,128] -> [32, 64, 128]

        # 4-fusion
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
        self.post_audio_layer_1 = nn.Linear(self.prompt_dim*2, args.post_audio_dim)# (64-->32)
        #self.post_audio_layer_1 = nn.Linear(30, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim) # 32-->32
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
        elif self_type == "cross_prompt":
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
      
    def forward(self, text, audio, video):
        audio, audio_lengths = audio #(32,375,5)
        video, video_lengths = video #(32,500,20)
        text_raw = text #(32,3,50)
        text_bert = self.text_model(text)#[32,50,768]
        
        audio_lengths = audio_lengths.cpu().to(torch.int64)
        video_lengths = video_lengths.cpu().to(torch.int64)
        mask_len = torch.sum(text[:,1,:], dim=1, keepdim=True)#(b,1)
        text_lengths = mask_len.squeeze().int().detach().cpu()
 
        ###Structure 1 --> Align
        text_emb = self.text_proj(text_bert) #(B,50,128)
        s_l = self.text_pool(text_emb) #(B,64,128)(B,L,D)
        audio_emb = self.audio_proj(audio)
        s_a = self.audio_pool(audio_emb) #(B,64,128)
        video_emb = self.video_proj(video)
        s_v = self.video_pool(video_emb) #(B,64,128)

        proj_x_l = s_l #(B,L,D)(32,64,128)
        proj_x_a = s_a #(B,L,D)
        proj_x_v = s_v #(B,L,D)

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
            text_early, t_hidden  = self.text_model2(proj_x_l, text_lengths)#(32,64,128)-->(32,64,32)|(32,32) 
            audio_early, a_hidden  = self.audio_model(proj_x_a, audio_lengths)#(32,64,128) -->(32,64,32)|(32,32)
            video_early, v_hidden  = self.video_model(proj_x_v, video_lengths)#(32,64,128) --> (32,64,32)|(32,32)

        ###Structure 3--Transformer
        # (50,B,30) (B,16,30)-->(16,B,30) (l,a,v)(0,1,2)  #(32,768,50)(B,D,L)
        text_early = text_early.permute(1, 0, 2)#(B,L,D)-->(L,B,D) ;;(64,32,32)
        audio_early = audio_early.permute(1, 0, 2)#(32,64,32)-->(L,B,D)
        video_early = video_early.permute(1, 0, 2)#(32,64,32)-->(L,B,D)

        h_l = text_early #(64+16,32,32)
        h_l = self.trans_l_mem(h_l)#[80,32,30]
        if type(h_l) == tuple:
            h_l = h_l[0]
        last_h_l = last_hl = h_l[-1] #(32,32)
        last_h_l =  torch.cat([last_h_l, t_hidden], dim=-1) #(32,32+32)

        #(50,32,768) (16,32,768)
        h_a = audio_early #(64+16,32,32)
        h_a = self.trans_a_mem(h_a) #(80,32,32)
        if type(h_a) == tuple:
            h_a = h_a[0]
        last_h_a = last_ha = h_a[-1] #(32,32)
        last_h_a =  torch.cat([last_h_a, a_hidden], dim=-1) #(32,32+32)

        h_v = video_early #(64+16,32,32)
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
        text_h = self.post_text_dropout(last_h_l)# last_h_l
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False)
        # audio
        audio_h = self.post_audio_dropout(last_h_a) # last_h_a
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False)
        # vision
        video_h = self.post_video_dropout(last_h_v) #last_h_v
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
        output, final_states = self.rnn(packed_sequence)#[0]:(2,32,128) [1]:(2,32,128)
        output, _ = pad_packed_sequence(output, batch_first=True)  # (B, L, H)(32,64,128)

        h1 = self.dropout(final_states[0].squeeze())
        h2 = self.dropout(output)
        #y_1 = self.linear_1(h1) #(32,30)
        y_1 = self.linear_1(h1[-1]) #two floor(B,D)(32,32)
        y_2 = self.linear_1(h2) #(32,64,32)
        return y_2, y_1
