import math

import torch
import torch.nn as nn

# Code adapted from the fairseq repo.

#为输入时序特征生成 “位置索引”（即每个非填充位置对应的时序序号）
def make_positions(tensor, padding_idx, left_pad):

    """Replace non-padding symbols with their position numbers.
    Position numbers begin at padding_idx+1.
    Padding symbols are ignored, but it is necessary to specify whether padding
    is added on the left side (left_pad=True) or right side (left_pad=False).
    """
    max_pos = padding_idx + 1 + tensor.size(1)
    device = tensor.get_device()
    buf_name = f'range_buf_{device}'
    if not hasattr(make_positions, buf_name):
        setattr(make_positions, buf_name, tensor.new())
    setattr(make_positions, buf_name, getattr(make_positions, buf_name).type_as(tensor))
    if getattr(make_positions, buf_name).numel() < max_pos:
        torch.arange(padding_idx + 1, max_pos, out=getattr(make_positions, buf_name))
    mask = tensor.ne(padding_idx)
    positions = getattr(make_positions, buf_name)[:tensor.size(1)].expand_as(tensor)
    if left_pad:
        positions = positions - mask.size(1) + mask.long().sum(dim=1).unsqueeze(1)
    new_tensor = tensor.clone()
    return new_tensor.masked_scatter_(mask, positions[mask]).long()




#生成正弦位置嵌入
class SinusoidalPositionalEmbedding(nn.Module):
    """This module produces sinusoidal positional embeddings of any length.
    Padding symbols are ignored, but it is necessary to specify whether padding
    is added on the left side (left_pad=True) or right side (left_pad=False).
    """

    def __init__(self, embedding_dim, padding_idx=0, left_pad=0, init_size=128):
        super().__init__()
        self.embedding_dim = embedding_dim  # 位置嵌入的维度（需与模态特征维度一致，如proj_dim）
        self.padding_idx = padding_idx      # 填充标记索引（默认0，与多模态数据填充配置一致）
        self.left_pad = left_pad            # 填充方向（默认0=右填充，适配数据）
        self.weights = dict()               # 按设备缓存位置嵌入（适配多GPU训练）
        # 注册空浮点张量（用于获取当前模型的 dtype 和 device）
        self.register_buffer('_float_tensor', torch.FloatTensor(1))

    @staticmethod  #生成正弦嵌入矩阵
    def get_embedding(num_embeddings, embedding_dim, padding_idx=None):
        """Build sinusoidal embeddings.
        This matches the implementation in tensor2tensor, but differs slightly
        from the description in Section 3.5 of "Attention Is All You Need".
        """
        half_dim = embedding_dim // 2 # 1. 计算半维度（正弦和余弦各占一半维度）

         # 2. 生成频率因子（按指数衰减，确保不同位置的嵌入差异）
        emb = math.log(10000) / (half_dim - 1)# 对数衰减系数
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float) * -emb)# 频率向量（形状：half_dim）
        emb = torch.arange(num_embeddings, dtype=torch.float).unsqueeze(1) * emb.unsqueeze(0)# 3. 生成位置×频率矩阵（形状：num_embeddings × half_dim）
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1).view(num_embeddings, -1) # 4. 拼接正弦和余弦分量（形状：num_embeddings × embedding_dim）
        if embedding_dim % 2 == 1: # 5. 若嵌入维度为奇数，补零（确保维度与输入一致）
            # zero pad
            emb = torch.cat([emb, torch.zeros(num_embeddings, 1)], dim=1)
        if padding_idx is not None:# 6. 填充位置嵌入设为0（避免填充位置影响有效特征）
            emb[padding_idx, :] = 0
        return emb

    def forward(self, input):
        """Input is expected to be of size [bsz x seqlen]."""
        bsz, seq_len = input.size()# 1. 获取输入形状与设备
        max_pos = self.padding_idx + 1 + seq_len# 2. 计算所需最大位置数（padding_idx+1 到 padding_idx+1+seq_len）
        device = input.get_device()
        if device not in self.weights or max_pos > self.weights[device].size(0): # 3. 生成/复用位置嵌入矩阵（按设备缓存，避免重复计算）
            # recompute/expand embeddings if needed# 生成新的嵌入矩阵（覆盖当前最大位置数）
            self.weights[device] = SinusoidalPositionalEmbedding.get_embedding(
                max_pos,
                self.embedding_dim,
                self.padding_idx,
            )
        self.weights[device] = self.weights[device].type_as(self._float_tensor).to(input.device)# 确保嵌入类型与模型一致（如FP16/FP32）
        positions = make_positions(input, self.padding_idx, self.left_pad)# 4. 生成位置索引（调用make_positions，区分有效/填充位置）
        #return self.weights[device].index_select(0, positions.view(-1)).view(bsz, seq_len, -1).detach()
        return self.weights[device].index_select(0, positions.reshape(-1)).reshape(bsz, seq_len, -1).detach() # 5. 索引获取对应位置的嵌入（展平→索引→重塑，适配批次）# detach：位置嵌入固定，不参与训练
    #返回模块支持的最大时序长度（默认 1e5，远超多模态数据的时序长度，如文本最长 50 词、音频最长 100 帧


    def max_positions(self):
        """Maximum number of supported positions."""
        return int(1e5)  # an arbitrary large number# an arbitrary large number# 足够大的固定值，适配绝大多数多模态时序场景