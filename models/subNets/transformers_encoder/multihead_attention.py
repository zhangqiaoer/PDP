import torch
from torch import nn
from torch.nn import Parameter
import torch.nn.functional as F
import sys

# Code adapted from the fairseq repo.

class MultiheadAttention(nn.Module):
    """Multi-headed attention.
    See "Attention Is All You Need" for more details.
    """

    def __init__(self, embed_dim, num_heads, attn_dropout=0.,
                 bias=True, add_bias_kv=False, add_zero_attn=False):
        super().__init__()
         # 1. 基础维度配置（确保多头注意力可正确拆分与合并）
        self.embed_dim = embed_dim# 输入特征总维度
        self.num_heads = num_heads# 注意力头数
        self.attn_dropout = attn_dropout
        self.head_dim = embed_dim // num_heads# 单个注意力头的维度（总维度需被头数整除）
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"
        self.scaling = self.head_dim ** -0.5  # 缩放因子（1/√(头维度)，缓解注意力计算中数值过大）
        
         # 2. 输入投影层（Query、Key、Value共享一个线性层，减少参数）
        # 权重形状：(3*embed_dim, embed_dim) → 对应Query、Key、Value的投影权重（各占embed_dim）
        self.in_proj_weight = Parameter(torch.Tensor(3 * embed_dim, embed_dim))
        self.register_parameter('in_proj_bias', None)# 偏置默认None，需手动启用
        if bias:
            self.in_proj_bias = Parameter(torch.Tensor(3 * embed_dim))# 偏置形状：(3*embed_dim,)
         
         # 3. 输出投影层（合并多头注意力结果，映射回原维度）
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        if add_bias_kv: # 4. 可选：添加固定的Key/Value偏置
            self.bias_k = Parameter(torch.Tensor(1, 1, embed_dim))
            self.bias_v = Parameter(torch.Tensor(1, 1, embed_dim))
        else:
            self.bias_k = self.bias_v = None

        # 5. 可选：添加零注意力
        self.add_zero_attn = add_zero_attn
        
         # 6. 参数初始化
        self.reset_parameters()

     #参数初始化
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj_weight)# 1. 输入投影层权重：Xavier均匀初始化（使输入输出方差一致，缓解梯度消失）
        nn.init.xavier_uniform_(self.out_proj.weight) # 2. 输出投影层权重：Xavier均匀初始化
        if self.in_proj_bias is not None: # 3. 偏置初始化：若启用偏置，全部初始化为0（避免初始偏置引入噪声）
            nn.init.constant_(self.in_proj_bias, 0.)
            nn.init.constant_(self.out_proj.bias, 0.)
        if self.bias_k is not None:# 4. 可选Key/Value偏置：Xavier正态初始化（若启用）
            nn.init.xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            nn.init.xavier_normal_(self.bias_v)

#前项传播“输入投影→多头拆分→注意力计算→多头合并→输出投影” 的全流程
    def forward(self, query, key, value, attn_mask=None):
        """Input shape: Time x Batch x Channel
        Self-attention can be implemented by passing in the same arguments for
        query, key and value. Timesteps can be masked by supplying a T x T mask in the
        `attn_mask` argument. Padding elements can be excluded from
        the key by passing a binary ByteTensor (`key_padding_mask`) with shape:
        batch x src_len, where padding elements are indicated by 1s.
        """

        # 1. 判断注意力模式（自注意力/跨模态注意力）
        qkv_same = query.data_ptr() == key.data_ptr() == value.data_ptr()# 自注意力（Q=K=V）
        kv_same = key.data_ptr() == value.data_ptr()# 跨模态注意力（K=V≠Q）

        # 2. 验证输入维度（确保与初始化配置一致）
        tgt_len, bsz, embed_dim = query.size()
        assert embed_dim == self.embed_dim
        assert list(query.size()) == [tgt_len, bsz, embed_dim]
        assert key.size() == value.size()

        aved_state = None
        # 3. 输入投影：将Query、Key、Value映射到相同维度（共享in_proj_weight）
        if qkv_same:
            # self-attention
            q, k, v = self.in_proj_qkv(query)# 自注意力模式：Q=K=V，一次投影后拆分
        elif kv_same: #  跨模态注意力模式  1：K=V≠Q，分别投影Q和KV
            # encoder-decoder attention
            q = self.in_proj_q(query)

            if key is None:
                assert value is None
                k = v = None
            else:
                k, v = self.in_proj_kv(key)
        else:#2：K≠V≠Q，分别投影（未使用，默认KV相同）
            q = self.in_proj_q(query)
            k = self.in_proj_k(key)
            v = self.in_proj_v(value)
        #q *= self.scaling
        q = q.contiguous() * self.scaling # 4. 缩放Query（缓解注意力分数过大导致的softmax饱和）

        if self.bias_k is not None:# 若启用固定Key/Value偏置
            assert self.bias_v is not None
            k = torch.cat([k, self.bias_k.repeat(1, bsz, 1)])
            v = torch.cat([v, self.bias_v.repeat(1, bsz, 1)])
            if attn_mask is not None:# 掩码同步扩展（适配拼接后的Key长度）
                attn_mask = torch.cat([attn_mask, attn_mask.new_zeros(attn_mask.size(0), 1)], dim=1)

        #多头拆分：并行计算注意力
        # Query拆分：(tgt_len, bsz, embed_dim) → (tgt_len, bsz*num_heads, head_dim) → (bsz*num_heads, tgt_len, head_dim)
        q = q.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        if k is not None:
             # Key拆分：(src_len, bsz, embed_dim) → (src_len, bsz*num_heads, head_dim) → (bsz*num_heads, src_len, head_dim)
            k = k.contiguous().view(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        if v is not None: # Value拆分：与Key一致
            v = v.contiguous().view(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)

        src_len = k.size(1)# 拆分后Key的时序长度

        if self.add_zero_attn:# 若启用零注意力
            src_len += 1
            k = torch.cat([k, k.new_zeros((k.size(0), 1) + k.size()[2:])], dim=1)#k.new_zeros 是 创建一个与 k 相同类型和设备（如 CUDA 或 CPU）并填充为 0 的新张量的方法
            v = torch.cat([v, v.new_zeros((v.size(0), 1) + v.size()[2:])], dim=1)
            if attn_mask is not None:
                attn_mask = torch.cat([attn_mask, attn_mask.new_zeros(attn_mask.size(0), 1)], dim=1)
        
         # attentionweight=Q·Kᵀ 1. 计算注意力分数（点积）：QK(bsz*num_heads, tgt_len, src_len) 
        attn_weights = torch.bmm(q, k.transpose(1, 2)) #(bsz*num_heads, tgt_len, head_dim)*(bsz*num_heads, src_len, head_dim)--->(bsz * num_heads, tgt_len,src_len)
        assert list(attn_weights.size()) == [bsz * self.num_heads, tgt_len, src_len]

        if attn_mask is not None: # 2. 应用注意力掩码（屏蔽无效位置，如未来时序、缺失模态特征）
            try:
                attn_weights += attn_mask.unsqueeze(0)# 扩展批次维度，适配多头
            except:
                print(attn_weights.shape)
                print(attn_mask.unsqueeze(0).shape)
                assert False# 维度不匹配时报错
                
         # 3. 计算注意力权重（softmax归一化+dropout正则化） 
        attn_weights = F.softmax(attn_weights.float(), dim=-1).type_as(attn_weights)
        # attn_weights = F.relu(attn_weights)
        # attn_weights = attn_weights / torch.max(attn_weights)
        attn_weights = F.dropout(attn_weights, p=self.attn_dropout, training=self.training)

         #attention=attentionweight*V 4. 计算注意力输出（权重×Value）：(bsz * num_heads, tgt_len,src_len)* (bsz*num_heads, src_len, head_dim)---> (bsz*num_heads, tgt_len, head_dim)
        attn = torch.bmm(attn_weights, v) #V
        assert list(attn.size()) == [bsz * self.num_heads, tgt_len, self.head_dim]

         #合并多头  # transpose(0, 1).contiguous() 转置回(tgt_len, bsz*num_heads, head_dim）   .view(tgt_len, bsz, embed_dim)  # 合并多头（num_heads×head_dim=embed_dim）
        attn = attn.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        attn = self.out_proj(attn) # 2. 输出投影：映射回原维度（确保输出与输入维度一致，便于后续残差连接）

        # average attention weights over heads# 3. 注意力权重处理：平均多头权重
        attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) #(bsz * num_heads, tgt_len,src_len)   .view(bsz, self.num_heads, tgt_len, src_len)  分头拆开注意力
        attn_weights = attn_weights.sum(dim=1) / self.num_heads  #沿注意力头维度  多头权重平均
        return attn, attn_weights #计算注意力输出和注意力权重

    def in_proj_qkv(self, query):
        return self._in_proj(query).chunk(3, dim=-1)# 沿最后一维（embed_dim）拆分为3份

    def in_proj_kv(self, key):
        return self._in_proj(key, start=self.embed_dim).chunk(2, dim=-1)

    def in_proj_q(self, query, **kwargs):
        return self._in_proj(query, end=self.embed_dim, **kwargs)

    def in_proj_k(self, key):
        return self._in_proj(key, start=self.embed_dim, end=2 * self.embed_dim)

    def in_proj_v(self, value):
        return self._in_proj(value, start=2 * self.embed_dim)

    #底层投影实现，通过切片in_proj_weight获取对应部分的权重。
    def _in_proj(self, input, start=0, end=None, **kwargs):
        weight = kwargs.get('weight', self.in_proj_weight)
        bias = kwargs.get('bias', self.in_proj_bias)
        weight = weight[start:end, :]
        if bias is not None:
            bias = bias[start:end]
        return F.linear(input, weight, bias)
