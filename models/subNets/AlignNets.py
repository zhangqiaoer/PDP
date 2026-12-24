import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parameter import Parameter
from torch.nn.init import xavier_uniform, xavier_normal, orthogonal

__all__ = ['AlignSubNet']


#CTC（Connectionist Temporal Classification）是经典的 “无对齐标注” 时序对齐算法，无需手动标注模态间的位置对应关系，即可实现动态对齐；
#LSTM 层输出含 “空白位置”（out_seq_len+1），是 CTC 算法的核心设计 —— 用于处理源模态与目标模态时序长度不匹配时的 “插入 / 删除” 操作（如音频帧多于文本 token 时，部分帧映射到空白位置）。
class CTCModule(nn.Module):
    def __init__(self, in_dim, out_seq_len):
        '''
        This module is performing alignment from A (e.g., audio) to B (e.g., text).
        :param in_dim: Dimension for input modality A
        :param out_seq_len: Sequence length for output modality B
        From: https://github.com/yaohungt/Multimodal-Transformer
        '''
        super(CTCModule, self).__init__()
        # Use LSTM for predicting the position from A to B
        # 1. 定义LSTM层：预测源模态到目标模态的位置（含空白位置，用于CTC算法）
        # 输入维度：in_dim（源模态特征维度）；输出维度：out_seq_len+1（目标长度+1个空白位置）
        # 2层LSTM，batch_first=True（输入形状为[batch_size, seq_len, dim]）
        self.pred_output_position_inclu_blank = nn.LSTM(in_dim, out_seq_len+1, num_layers=2, batch_first=True) # 1 denoting blank # 1 denoting blank（1个空白位置，CTC算法必需）
        
        self.out_seq_len = out_seq_len# 2. 记录目标模态时序长度（后续对齐判断依据）
        
        self.softmax = nn.Softmax(dim=2) # 3. Softmax层：将LSTM输出转为位置概率（沿特征维度归一化）

    def forward(self, x):
        '''
        :input x: Input with shape [batch_size x in_seq_len x in_dim]
        '''
        #:input x: 源模态输入，形状 [batch_size x in_seq_len x in_dim]（如[16, 299, 768]，16个样本，299帧音频，768维特征）
        # NOTE that the index 0 refers to blank. 索引0对应空白位置（blank），用于CTC算法的位置匹配
        # # 输出形状：[batch_size, in_seq_len, out_seq_len+1]（如[16, 299, 97]，97=96文本长度+1空白）
        pred_output_position_inclu_blank, _ = self.pred_output_position_inclu_blank(x)
        # # 2. 计算位置概率：沿目标长度维度（dim=2）做Softmax，得到每个源位置对应目标位置的概率
        prob_pred_output_position_inclu_blank = self.softmax(pred_output_position_inclu_blank) # batch_size x in_seq_len x out_seq_len+1
         # 3. 移除空白位置概率：取索引1~out_seq_len（排除空白位置0）
        prob_pred_output_position = prob_pred_output_position_inclu_blank[:, :, 1:] # batch_size x in_seq_len x out_seq_len
        # 4. 转置概率矩阵：将维度从[in_seq_len, out_seq_len]转为[out_seq_len, in_seq_len]
        prob_pred_output_position = prob_pred_output_position.transpose(1,2) # batch_size x out_seq_len x in_seq_len
         # 形状：[batch_size x out_seq_len x in_seq_len]（如[16, 96, 299]）
         # 5. 计算对齐后的特征：概率矩阵 × 源模态特征（加权求和，得到目标长度的特征）
        pseudo_aligned_out = torch.bmm(prob_pred_output_position, x) # batch_size x out_seq_len x in_dim
         # 形状：[batch_size x out_seq_len x in_dim]（如[16, 96, 768]，音频对齐到文本长度96）
        # pseudo_aligned_out is regarded as the aligned A (w.r.t B)
        # return pseudo_aligned_out, (pred_output_position_inclu_blank)
        return pseudo_aligned_out # 返回对齐后的源模态特征（视为“适配目标模态长度的特征”）


# 多模态对齐子网络：支持三种对齐方式
# mode: 对齐策略（avg_pool：平均池化；ctc：CTC动态对齐；conv1d：1D卷积降维）     
# CTC对齐：通过LSTM网络来预测源模态（如音频）与目标模态（如文本）之间的对齐关系。CTC能够处理源模态和目标模态的时序长度不一致的问题，比如音频比文本长，CTC会自动调整音频帧与文本的对应关系。
# 平均池化对齐：通过对每个模态进行池化，将不等长的序列压缩到统一长度。比如，音频的帧数较多，可以通过池化操作将它缩小到与文本长度一致。
# 1D卷积对齐：使用卷积操作来对不同长度的序列进行处理，使其最终输出一个统一的长度。
class AlignSubNet(nn.Module):
    def __init__(self, args, mode):
        """
        mode: the way of aligning
            avg_pool, ctc, conv1d
        """
        super(AlignSubNet, self).__init__()
        assert mode in ['avg_pool', 'ctc', 'conv1d']
        # 1. 从超参数获取三模态的特征维度与时序长度
        in_dim_t, in_dim_a, in_dim_v = args.feature_dims
        seq_len_t, seq_len_a, seq_len_v = args.seq_lens
        self.dst_len = seq_len_t# 目标对齐长度：默认对齐到文本长度（核心模态）
        self.mode = mode# 记录当前对齐策略

        self.ALIGN_WAY = {
            'avg_pool': self.__avg_pool,
            'ctc': self.__ctc,
            'conv1d': self.__conv1d
        }
        # 3. 初始化对应策略的核心层
        if mode == 'conv1d': # 1D卷积层：将各模态时序长度压缩/扩展到目标长度（kernel_size=1，仅改变时序维度）
            self.conv1d_T = nn.Conv1d(seq_len_t, self.dst_len, kernel_size=1, bias=False)
            self.conv1d_A = nn.Conv1d(seq_len_a, self.dst_len, kernel_size=1, bias=False)
            self.conv1d_V = nn.Conv1d(seq_len_v, self.dst_len, kernel_size=1, bias=False)
        elif mode == 'ctc':# CTC对齐模块：为每个模态创建CTCModule（输入维度为模态特征维度，目标长度为文本长度）
            self.ctc_t = CTCModule(in_dim_t, self.dst_len)
            self.ctc_a = CTCModule(in_dim_a, self.dst_len)
            self.ctc_v = CTCModule(in_dim_v, self.dst_len)

    def get_seq_len(self):#返回目标对齐长度
        return self.dst_len
    
    def __ctc(self, text_x, audio_x, video_x):#CTC 动态对齐
        text_x = self.ctc_t(text_x) if text_x.size(1) != self.dst_len else text_x # 文本对齐：若当前长度≠目标长度，调用CTC模块对齐；否则直接返回
        audio_x = self.ctc_a(audio_x) if audio_x.size(1) != self.dst_len else audio_x # 音频对齐：同理，通过CTCModule将音频对齐到文本长度
        video_x = self.ctc_v(video_x) if video_x.size(1) != self.dst_len else video_x
        return text_x, audio_x, video_x# 返回对齐后的三模态特征（均为[batch_size, dst_len, dim]）

    def __avg_pool(self, text_x, audio_x, video_x):#平均池化对齐
        def align(x): # 嵌套函数：实现单模态的平均池化对齐（统一处理逻辑）
            raw_seq_len = x.size(1)# 当前模态的原始时序长度（如音频299）
            if raw_seq_len == self.dst_len:# 若长度一致，直接返回
                return x
            if raw_seq_len // self.dst_len == raw_seq_len / self.dst_len:# 计算池化参数：判断原始长度是否能被目标长度整除
                pad_len = 0 # 无需填充（如299无法整除96，此分支不触发）
                pool_size = raw_seq_len // self.dst_len# 池化核大小（如192//96=2）
            else:# 需填充：填充长度=目标长度 - 原始长度%目标长度（如96 - 299%96=96-23=73）
                pad_len = self.dst_len - raw_seq_len % self.dst_len
                pool_size = raw_seq_len // self.dst_len + 1  # 池化核大小（如299//96+1=3+1=4）
            # 填充：用模态最后一个时序位置的特征填充（避免引入噪声，常用策略）
            pad_x = x[:, -1, :].unsqueeze(1).expand([x.size(0), pad_len, x.size(-1)])
             # 拼接原始特征与填充特征：形状变为[batch_size, raw_seq_len+pad_len, dim]
            x = torch.cat([x, pad_x], dim=1).view(x.size(0), pool_size, self.dst_len, -1)
            x = x.mean(dim=1)# 重塑特征：将时序维度拆分为“池化核数×目标长度”（如[16, 372, 768]→[16,4,96,768]）
            return x
        text_x = align(text_x)
        audio_x = align(audio_x)# 分别对文本、音频、视觉执行平均池化对齐
        video_x = align(video_x)
        return text_x, audio_x, video_x
    
    def __conv1d(self, text_x, audio_x, video_x):
        text_x = self.conv1d_T(text_x) if text_x.size(1) != self.dst_len else text_x
        audio_x = self.conv1d_A(audio_x) if audio_x.size(1) != self.dst_len else audio_x
        video_x = self.conv1d_V(video_x) if video_x.size(1) != self.dst_len else video_x
        return text_x, audio_x, video_x
 
    def forward(self, text_x, audio_x, video_x):
        # already aligned# 若三模态时序长度已一致，直接返回（跳过对齐，提升效率）
        if text_x.size(1) == audio_x.size(1) == video_x.size(1):
            return text_x, audio_x, video_x
         # 按当前mode调用对应对齐策略，返回对齐后的三模态特征
        return self.ALIGN_WAY[self.mode](text_x, audio_x, video_x)