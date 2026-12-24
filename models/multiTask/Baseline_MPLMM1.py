import torch
import torch.nn.functional as F
from torch import nn
from models.subNets.transformers_encoder.transformer import TransformerEncoder 
from transformers import RobertaModel, Data2VecAudioModel
from config.paths import pretrained_dir

__all__ = ['Baseline_MPLMM1']

'''
MOSI: baseline-MPLMM student#学生模型
'''

class Baseline_MPLMM1(nn.Module):
    def __init__(self, hyp_params):
        super(Baseline_MPLMM1, self).__init__()
        # 加载预训练的文本模型和音频模型
        self.text_model = RobertaModel.from_pretrained(pretrained_dir('roberta-large')) # roberta 
        self.data2vec_model = Data2VecAudioModel.from_pretrained(pretrained_dir('data2vec-audio-base')) # audio 
        
        self.orig_d_l, self.orig_d_a, self.orig_d_v =   (1024,768,20) # 文本、音频、视频的原始特征维度
        self.d_l, self.d_a, self.d_v = (30,30,30) #self.prompt_dim# 处理后的文本、音频、视频特征维度（与prompt维度相关）
        # 从超参数中获取模型配置
        self.use_bert = hyp_params.use_bert# 是否使用BERT
        self.num_heads = hyp_params.num_heads # Transformer的头数
        self.layers = hyp_params.layers# Transformer的层数
        self.attn_dropout = hyp_params.attn_dropout# 注意力dropout率
        self.attn_dropout_a = hyp_params.attn_dropout_a  # 音频注意力dropout率
        self.attn_dropout_v = hyp_params.attn_dropout_v  # 视频注意力dropout率
        self.relu_dropout = hyp_params.relu_dropout  # ReLU激活后的dropout率
        self.res_dropout = hyp_params.res_dropout  # 残差连接后的dropout率
        self.out_dropout = 0.1  # 输出层的dropout率
        self.embed_dropout = hyp_params.embed_dropout  # 嵌入层的dropout率
        self.attn_mask = hyp_params.attn_mask  # 注意力掩码
        
        self.prompt_length = hyp_params.prompt_length  # prompt的长度
        self.prompt_dim = 30  # prompt的维度
        self.llen, self.alen, self.vlen = (96,299,500)  # 文本、音频、视频的序列长度
        combined_dim = self.d_l + self.d_a + self.d_v  # 组合特征维度（初始计算）
        combined_dim = 2 * (self.d_l + self.d_a + self.d_v)  # 组合特征维度（修正为2倍）
        output_dim = 1  # 输出维度（回归任务，如情感分析的得分）
        # 定义生成式prompt参数（3种模态，维度为prompt_dim×prompt_length）
        generative_prompt = torch.zeros(3, self.prompt_dim, self.prompt_length)#(3,30,16) # 初始化生成式prompt为全零
        self.generative_prompt = nn.Parameter(generative_prompt)# 将生成式prompt注册为可学习参数
        # 定义模态转换的MLP层（用于从一种模态特征转换到另一种模态的prompt维度）
        self.l2a = MLPLayer(self.orig_d_l, self.prompt_dim)
        self.l2v = MLPLayer(self.orig_d_l, self.prompt_dim)
        self.v2a = MLPLayer(self.orig_d_v, self.prompt_dim)
        self.v2l = MLPLayer(self.orig_d_v, self.prompt_dim)
        self.a2v = MLPLayer(self.orig_d_a, self.prompt_dim)
        self.a2l = MLPLayer(self.orig_d_a, self.prompt_dim)# 音频到文本
        # 定义用于处理缺失模态时的长度对齐MLP层（融合prompt和其他模态信息以匹配目标模态长度）
        self.l_ap = MLPLayer(self.prompt_length + self.alen, self.llen, True)#(16+375,50)# 结合prompt和音频长度，输出文本长度
        self.l_vp = MLPLayer(self.prompt_length + self.vlen, self.llen, True)#(16+500,50)# 结合prompt和视频长度，输出文本长度
        self.l_avp = MLPLayer(
            self.prompt_length + self.alen + self.vlen, self.llen, True
        )# 结合prompt、音频和视频长度，输出文本长度

        self.a_lp = MLPLayer(self.prompt_length + self.llen, self.alen, True) # 结合prompt和文本长度，输出音频长度
        self.a_vp = MLPLayer(self.prompt_length + self.vlen, self.alen, True) # 结合prompt和视频长度，输出音频长度
        self.a_lvp = MLPLayer(
            self.prompt_length + self.llen + self.vlen, self.alen, True
        )# 结合prompt、文本和视频长度，输出音频长度

        self.v_ap = MLPLayer(self.prompt_length + self.alen, self.vlen, True)
        self.v_lp = MLPLayer(self.prompt_length + self.llen, self.vlen, True)
        self.v_alp = MLPLayer(
            self.prompt_length + self.alen + self.llen, self.vlen, True
        )

        # 1. Temporal convolutional layers# 1. 时间卷积层（用于将原始模态特征维度转换为目标维度）
        self.proj_l = nn.Conv1d(
            self.orig_d_l, self.d_l, kernel_size=1, padding=0, bias=False
        )# 文本特征投影（1D卷积，核大小1）
        self.proj_a = nn.Conv1d(
            self.orig_d_a, self.d_a, kernel_size=1, padding=0, bias=False
        )
        self.proj_v = nn.Conv1d(
            self.orig_d_v, self.d_v, kernel_size=1, padding=0, bias=False
        )

        # modality-signal prompts# 模态信号prompt（用于标记模态是否存在）
        self.promptl_m = nn.Parameter(torch.zeros(self.prompt_dim, self.llen))#(30,50)
        self.prompta_m = nn.Parameter(torch.zeros(self.prompt_dim, self.alen))#(30,375)# 音频不存在时的prompt
        self.promptv_m = nn.Parameter(torch.zeros(self.prompt_dim, self.vlen))#(30,20)
        self.promptl_nm = nn.Parameter(torch.zeros(self.prompt_dim, self.llen))
        self.prompta_nm = nn.Parameter(torch.zeros(self.prompt_dim, self.alen))# 音频存在时的prompt
        self.promptv_nm = nn.Parameter(torch.zeros(self.prompt_dim, self.vlen))

        # missing-type prompts# 缺失类型prompt（3种缺失类型，长度为prompt_length，维度为prompt_dim）
        self.missing_type_prompt = nn.Parameter(
            torch.zeros(3, self.prompt_length, self.prompt_dim)
        )#(3,16,30)
        # 模态映射矩阵（用于结合模态prompt和缺失类型prompt）
        self.m_a = nn.Parameter(torch.zeros(self.alen, 2 * self.prompt_dim))
        self.m_v = nn.Parameter(torch.zeros(self.vlen, 2 * self.prompt_dim))
        self.m_l = nn.Parameter(torch.zeros(self.llen, 2 * self.prompt_dim))

        # 2. Crossmodal Attentions跨模态注意力模块（用于不同模态间的特征交互）
        self.trans_l_with_a = self.get_network(self_type="la")
        self.trans_l_with_v = self.get_network(self_type="lv")

        self.trans_a_with_l = self.get_network(self_type="al")# 音频与文本的跨注意力
        self.trans_a_with_v = self.get_network(self_type="av")# 音频与视频的跨注意力

        self.trans_v_with_l = self.get_network(self_type="vl")
        self.trans_v_with_a = self.get_network(self_type="va")

        # 3. Self Attentions (Could be replaced by LSTMs, GRUs, etc.)自注意力模块（用于同一模态内的特征聚合，可替换为LSTM、GRU等）
        self.trans_l_mem = self.get_network(self_type="l_mem", layers=3)
        self.trans_a_mem = self.get_network(self_type="a_mem", layers=3)
        self.trans_v_mem = self.get_network(self_type="v_mem", layers=3) # 视频自注意力

        # Projection layers（用于特征融合和输出）
        self.proj1 = nn.Linear(combined_dim, combined_dim)#(180,180),第一层投影
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim) #输出层（映射到目标维度）
    # 获取Transformer网络（根据类型定义不同的嵌入维度和dropout率）
    def get_network(self, self_type="l", layers=-1):
        if self_type in ["l", "al", "vl"]:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ["a", "la", "va"]:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ["v", "lv", "av"]: # 视频相关的注意力
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        elif self_type == "l_mem": # 文本自注意力（维度为2*d_l）
            embed_dim, attn_dropout = 2 * self.d_l, self.attn_dropout
        elif self_type == "a_mem":
            embed_dim, attn_dropout = 2 * self.d_a, self.attn_dropout
        elif self_type == "v_mem":
            embed_dim, attn_dropout = 2 * self.d_v, self.attn_dropout
        else:
            raise ValueError("Unknown network type")
        # 返回定义好的Transformer编码器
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
    # 处理缺失模态，生成完整的特征（根据缺失模式填充或生成缺失的模态特征）
    def get_complete_data(self, x_l, x_a, x_v, missing_mode):#(5,375) (768,50) (20,500)
        # 扩展维度（增加batch维度）
        x_l, x_a, x_v = x_l.unsqueeze(dim=0), x_a.unsqueeze(dim=0), x_v.unsqueeze(dim=0)#(1,5,375) (1,768,50) (1,20,500)
        if missing_mode == 0:# 模式0：文本缺失，用音频和视频生成文本
            x_l = torch.cat(
                [self.generative_prompt[0, :, :], self.a2l(x_a)[0], self.v2l(x_v)[0]],
                dim=1,
            ).unsqueeze(dim=0)# 拼接生成式prompt、音频转文本、视频转文本特征
            x_l = self.l_avp(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m # 对齐长度并添加文本存在prompt
            x_a = self.proj_a(x_a) + self.prompta_nm# 音频投影并添加音频不缺失prompt
            x_v = self.proj_v(x_v) + self.promptv_nm# 视频投影并添加视频不缺失prompt
        elif missing_mode == 1:# 模式1：音频缺失，用文本和视频生成音频
            x_a = torch.cat(
                [self.generative_prompt[1, :, :], self.l2a(x_l)[0], self.v2a(x_v)[0]],
                dim=1,
            ).unsqueeze(dim=0)
            x_a = self.a_lvp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m
            x_v = self.proj_v(x_v) + self.promptv_nm
            x_l = self.proj_l(x_l) + self.promptl_nm
        elif missing_mode == 2:  # 模式2：视频缺失，用文本和音频生成视频
            x_v = torch.cat(
                [self.generative_prompt[2, :, :], self.l2v(x_l)[0], self.a2v(x_a)[0]],
                dim=1,
            ).unsqueeze(dim=0)
            x_v = self.v_alp(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_l = self.proj_l(x_l) + self.promptl_nm
            x_a = self.proj_a(x_a) + self.prompta_nm
        elif missing_mode == 3:# 模式3：文本和音频缺失，用视频生成
            x_l = torch.cat(
                [self.generative_prompt[0, :, :], self.v2l(x_v)[0]], dim=1
            ).unsqueeze(dim=0)#(1,30,16+500)
            x_a = torch.cat(
                [self.generative_prompt[1, :, :], self.v2a(x_v)[0]], dim=1
            ).unsqueeze(dim=0)#(1,30,16+500)
            x_l = self.l_vp(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m #(1,30,50)
            x_a = self.a_vp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m #(1,30,375)
            x_v = self.proj_v(x_v) + self.promptv_nm #(1,30,500)
        elif missing_mode == 4:# 模式4：文本和视频缺失，用音频生成
            x_l = torch.cat(
                [self.generative_prompt[0, :, :], self.a2l(x_a)[0]], dim=1
            ).unsqueeze(dim=0)
            x_v = torch.cat(
                [self.generative_prompt[2, :, :], self.a2v(x_a)[0]], dim=1
            ).unsqueeze(dim=0)
            x_l = self.l_ap(x_l.transpose(1, 2)).transpose(1, 2) + self.promptl_m
            x_v = self.v_ap(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_a = self.proj_a(x_a) + self.prompta_nm
        elif missing_mode == 5: # 模式5：音频和视频缺失，用文本生成
            x_a = torch.cat(
                [self.generative_prompt[1, :, :], self.l2a(x_l)[0]], dim=1
            ).unsqueeze(dim=0)
            x_v = torch.cat(
                [self.generative_prompt[2, :, :], self.l2v(x_l)[0]], dim=1
            ).unsqueeze(dim=0)
            x_a = self.a_lp(x_a.transpose(1, 2)).transpose(1, 2) + self.prompta_m
            x_v = self.v_lp(x_v.transpose(1, 2)).transpose(1, 2) + self.promptv_m
            x_l = self.proj_l(x_l) + self.promptl_nm
        else:# 无缺失模式：直接投影并添加不缺失prompt
            x_a = self.proj_a(x_a) + self.prompta_nm
            x_l = self.proj_l(x_l) + self.promptl_nm
            x_v = self.proj_v(x_v) + self.promptv_nm

        return x_l, x_a, x_v# 返回完整的特征

    def get_proj_matrix(self):# 获取投影矩阵（结合模态prompt和缺失类型prompt）
        a_v_l = (#完整模态
            self.prompta_nm @ self.m_a #(d_p,l_a) (l_a,2*d_p)
            + self.promptv_nm @ self.m_v
            + self.promptl_nm @ self.m_l
        ).unsqueeze(dim=0) #(1,30,60)# 增加batch维度
        am_v_l = (
            self.prompta_m @ self.m_a# 音频缺失
            + self.promptv_nm @ self.m_v
            + self.promptl_nm @ self.m_l
        ).unsqueeze(dim=0)# 增加batch维度
        a_vm_l = (
            self.prompta_nm @ self.m_a
            + self.promptv_m @ self.m_v# 视频缺失
            + self.promptl_nm @ self.m_l
        ).unsqueeze(dim=0)
        a_v_lm = (
            self.prompta_nm @ self.m_a
            + self.promptv_nm @ self.m_v
            + self.promptl_m @ self.m_l# 文本缺失
        ).unsqueeze(dim=0)
        am_vm_l = (
            self.prompta_m @ self.m_a
            + self.promptv_m @ self.m_v
            + self.promptl_nm @ self.m_l#只有文本不缺失
        ).unsqueeze(dim=0)
        am_v_lm = (
            self.prompta_m @ self.m_a
            + self.promptv_nm @ self.m_v#只有视频不缺失
            + self.promptl_m @ self.m_l
        ).unsqueeze(dim=0)
        a_vm_lm = (
            self.prompta_nm @ self.m_a#只有音频不缺失
            + self.promptv_m @ self.m_v
            + self.promptl_m @ self.m_l
        ).unsqueeze(dim=0)
        self.mp = torch.cat(
            [a_v_lm, am_v_l, a_vm_l, am_v_lm, a_vm_lm, am_vm_l, a_v_l], dim=0# 拼接所有模式的投影矩阵
        )#(7,30,60)
    # 前向传播方法
    def forward(self, text_inputs, text_mask, audio_inputs, audio_mask, 
                 vision_feature,vision_mask, missing_mod):#(32,50,768) (32,375,5)(32,500,20)
        #Text# 文本特征提取
        raw_output = self.text_model(text_inputs, text_mask, return_dict=True)        
        T_last_hidden_state = raw_output["last_hidden_state"] # [b,96,1024]# 获取最后一层隐藏状态 [b,96,1024]
        x_l =  T_last_hidden_state # 文本特征

        #Audio 
        audio_out = self.data2vec_model(audio_inputs, audio_mask, output_attentions=True)#False# 调用data2vec音频模型
        A_hidden_states = audio_out.last_hidden_state  # [b,299,768] # 获取最后一层隐藏状态 [b,299,768]
        x_a = A_hidden_states # 音频特征

        #Vision
        x_v = vision_feature # [b,500,20]# 视频特征 [b,500,20]

        # 特征转置并添加dropout（文本）
        x_l = F.dropout(
            x_l.transpose(1, 2), p=self.embed_dropout, training=self.training
        )#(32,768,50)
        x_a = x_a.transpose(1, 2)#(32,5,375)
        x_v = x_v.transpose(1, 2)#(32,500,20)
        xx_l, xx_a, xx_v = None, None, None# 初始化处理后的特征
        
         # 步骤4：缺失信号提示适配
        missing_mod = [6 for _ in range(x_a.size(0))]# 缺失模式列表（这里默认全为6，即无缺失）
        for idx in range(len(x_l)): # 对每个样本处理缺失模态
            x_l_temp, x_a_temp, x_v_temp = self.get_complete_data(
                x_l[idx], x_a[idx], x_v[idx], missing_mod[idx]
            )# 处理单个样本
            if xx_l is None:#第一次循环时，直接赋值
                xx_l = x_l_temp
                xx_a = x_a_temp
                xx_v = x_v_temp
            else:#新样本沿着 batch 维（dim=0）拼接到已有张
                xx_l = torch.cat([xx_l, x_l_temp], dim=0)
                xx_a = torch.cat([xx_a, x_a_temp], dim=0)
                xx_v = torch.cat([xx_v, x_v_temp], dim=0)
        #转置为Transformer输入格式（序列长度×batch×特征维度）
        proj_x_a = xx_a.permute(2, 0, 1)#(32,30,375)-->(375,32,30)
        proj_x_v = xx_v.permute(2, 0, 1)#(32,30,500)-->(500,32,30)
        proj_x_l = xx_l.permute(2, 0, 1)#(32,30,50)-->(50,32,30)
         
       # 步骤4：缺失类型提示适配
        self.get_proj_matrix()# 计算投影矩阵
        batch_prompt = None # 初始化batch级别的prompt
        for idx in range(len(x_l)):# 为每个样本生成缺失类型prompt
            if batch_prompt is None:#(3,16,30)
                batch_prompt = torch.matmul(# 缺失类型prompt与对应投影矩阵相乘
                    self.missing_type_prompt, self.mp[missing_mod[idx]]#P_MT' = P_MT · M_P（基础缺失类型提示 × 当前样本的缺失类型矩阵）
                ).unsqueeze(dim=0)#(3,16,30)*(30,60)-->(3,16,60)
            else:
                batch_prompt = torch.cat(# 拼接batch内的prompt
                    [
                        batch_prompt,
                        torch.matmul(
                            self.missing_type_prompt, self.mp[missing_mod[idx]]
                        ).unsqueeze(dim=0),
                    ],
                    dim=0,
                )

        batch_prompt = batch_prompt.transpose(0, 1)#(32,3,16,60)-->(3,32,16,60) b=32
        # 步骤5：跨模态注意力（叠加缺失类型提示）
        # 文本与其他模态的跨注意力及自注意力
        h_l_with_as = self.trans_l_with_a(proj_x_l, proj_x_a, proj_x_a)
        h_l_with_vs = self.trans_l_with_v(proj_x_l, proj_x_v, proj_x_v)
        h_ls = torch.cat([h_l_with_as, h_l_with_vs], dim=2)
        h_ls = torch.cat([h_ls, batch_prompt[0].transpose(0,1)], dim=0)
        h_ls = self.trans_l_mem(h_ls)
        if type(h_ls) == tuple:
            h_ls = h_ls[0]# 若返回元组，取第一个元素
        last_h_l = last_hs = h_ls[-1]# 取最后一个时间步的特征
       # 音频与其他模态的跨注意力及自注意力
        h_a_with_ls = self.trans_a_with_l(proj_x_a, proj_x_l, proj_x_l)
        h_a_with_vs = self.trans_a_with_v(proj_x_a, proj_x_v, proj_x_v)
        h_as = torch.cat([h_a_with_ls, h_a_with_vs], dim=2)
        h_as = torch.cat([h_as, batch_prompt[1].transpose(0,1)], dim=0)
        h_as = self.trans_a_mem(h_as)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = last_hs = h_as[-1]
        # 视频与其他模态的跨注意力及自注意力
        h_v_with_ls = self.trans_v_with_l(proj_x_v, proj_x_l, proj_x_l)
        h_v_with_as = self.trans_v_with_a(proj_x_v, proj_x_a, proj_x_a)
        h_vs = torch.cat([h_v_with_ls, h_v_with_as], dim=2)
        h_vs = torch.cat([h_vs, batch_prompt[2].transpose(0,1)], dim=0)
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = last_hs = h_vs[-1]
        last_hs = torch.cat([last_h_l, last_h_a, last_h_v], dim=1)# 融合所有模态的最后特征

        # A residual block# 残差块
        last_hs_proj = self.proj2(
            F.dropout(
                F.relu(self.proj1(last_hs)), p=self.out_dropout, training=self.training
            )
        )
        last_hs_proj += last_hs # 残差连接
        # 输出层
        output = self.out_layer(last_hs_proj)
        res = {
            'M': output,
        }
        return res 

# 定义MLP层（用于特征转换）
class MLPLayer(nn.Module):
    def __init__(self, dim, embed_dim, is_Fusion=False): # 输入维度、输出维度、是否为融合层
        super().__init__()
        if is_Fusion:
            self.conv = nn.Conv1d(dim, embed_dim, kernel_size=1, padding=0)# 融合用的1D卷积
        else:
            self.conv = nn.Conv1d(dim, embed_dim, kernel_size=1, padding=0)# 普通1D卷积
        self.act = nn.GELU()# GELU激活函数

    def forward(self, x):
        return self.act(self.conv(x)) # 卷积+激活