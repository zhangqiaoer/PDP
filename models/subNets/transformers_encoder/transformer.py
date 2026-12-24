import torch
from torch import nn
import torch.nn.functional as F
from models.subNets.transformers_encoder.position_embedding import SinusoidalPositionalEmbedding
from models.subNets.transformers_encoder.multihead_attention import MultiheadAttention
import math

class TransformerEncoder(nn.Module):
    """
    Transformer encoder consisting of *args.encoder_layers* layers. Each layer
    is a :class:`TransformerEncoderLayer`.
    Args:
        embed_tokens (torch.nn.Embedding): input embedding
        num_heads (int): number of heads
        layers (int): number of layers
        attn_dropout (float): dropout applied on the attention weights
        relu_dropout (float): dropout applied on the first layer of the residual block
        res_dropout (float): dropout applied on the residual block
        attn_mask (bool): whether to apply mask on the attention weights
    """

    def __init__(self, embed_dim, num_heads, layers, attn_dropout=0.0, relu_dropout=0.0, res_dropout=0.0,
                 embed_dropout=0.0, attn_mask=False):
        super().__init__()
        self.dropout = embed_dropout      # Embedding dropout # 嵌入层dropout  正则化，防止过拟合
        self.attn_dropout = attn_dropout# 注意力权重dropout（减少注意力冗余
        self.embed_dim = embed_dim# 输入特征维度（需与模态投影后维度一致
        self.embed_scale = math.sqrt(embed_dim)# 特征缩放因子（缓解注意力计算中梯度消失）
        self.embed_positions = SinusoidalPositionalEmbedding(embed_dim)# 3. 位置嵌入（时序特征必备，处理文本/音频/视频的时序信息）
        
        self.attn_mask = attn_mask# 4. 注意力掩码（可选，用于屏蔽未来时序信息，如文本处理中“不能看到后面的词”）

        self.layers = nn.ModuleList([])# 5. 编码器层堆叠（核心：layers层TransformerEncoderLayer
        for layer in range(layers):
            new_layer = TransformerEncoderLayer(embed_dim,
                                                num_heads=num_heads,
                                                attn_dropout=attn_dropout,
                                                relu_dropout=relu_dropout,
                                                res_dropout=res_dropout,
                                                attn_mask=attn_mask)
            self.layers.append(new_layer)

        self.register_buffer('version', torch.Tensor([2])) # 6. 输出归一化（可选，稳定训练
        self.normalize = True
        if self.normalize:
            self.layer_norm = LayerNorm(embed_dim)

    def forward(self, x_in, x_in_k = None, x_in_v = None):#输入预处理→多层编码→输出归一化” 的全流程，支持自注意力（单模态输入） 和跨模态注意力（多模态输入） 两种模式
        """
        Args:
            x_in (FloatTensor): embedded input of shape `(src_len, batch, embed_dim)`
            x_in_k (FloatTensor): embedded input of shape `(src_len, batch, embed_dim)`
            x_in_v (FloatTensor): embedded input of shape `(src_len, batch, embed_dim)`
        Returns:
            dict:
                - **encoder_out** (Tensor): the last encoder layer's output of
                  shape `(src_len, batch, embed_dim)`
                - **encoder_padding_mask** (ByteTensor): the positions of
                  padding elements of shape `(batch, src_len)`
        """
        # embed tokens and positions # 步骤1：输入特征预处理（缩放+位置嵌入+dropout）
        x = self.embed_scale * x_in 
        if self.embed_positions is not None:
            x += self.embed_positions(x_in.transpose(0, 1)[:, :, 0]).transpose(0, 1)   # Add positional embedding
        x = F.dropout(x, p=self.dropout, training=self.training)

         # 步骤2：跨模态注意力的Key/Value预处理（若输入多模态）,k,v分别来自另外的模态
        if x_in_k is not None and x_in_v is not None:
            # embed tokens and positions    
            x_k = self.embed_scale * x_in_k  # Key特征缩放
            x_v = self.embed_scale * x_in_v  # Value特征缩放
            if self.embed_positions is not None:# 为Key/Value添加位置嵌入（与主输入x的位置嵌入逻辑一致）
                x_k += self.embed_positions(x_in_k.transpose(0, 1)[:, :, 0]).transpose(0, 1)   # Add positional embedding
                x_v += self.embed_positions(x_in_v.transpose(0, 1)[:, :, 0]).transpose(0, 1)   # Add positional embedding
            x_k = F.dropout(x_k, p=self.dropout, training=self.training)
            x_v = F.dropout(x_v, p=self.dropout, training=self.training)
        
        # encoder layers# 步骤3：多层编码器处理（核心：逐层细化特征）
        intermediates = [x]
        for layer in self.layers:
            if x_in_k is not None and x_in_v is not None:# 跨模态注意力模式：输入x（Query）、x_k（Key）、x_v（Value）例如（如trans_l_with_a)文本（Query）与音频（Key/Value）的关联
                x = layer(x, x_k, x_v)
            else:# 自注意力模式：输入x（Query=Key=Value） 例如trans_l_mem）
                x = layer(x)
            intermediates.append(x)

         # 步骤4：输出归一化（稳定训练，尤其在多层堆叠后）
        if self.normalize:
            x = self.layer_norm(x)

        return x

    #获取编码器支持的最大时序长度
    def max_positions(self):
        """Maximum input length supported by the encoder."""
        if self.embed_positions is None:
            return self.max_source_positions# 若无位置嵌入，返回默认最大长度
        return min(self.max_source_positions, self.embed_positions.max_positions())# 取较小值（兼容位置嵌入）


#TransformerEncoderLayer是TransformerEncoder的单层实现，包含 “多头注意力模块” 和 “前馈网络模块”
class TransformerEncoderLayer(nn.Module):
    """Encoder layer block.
    In the original paper each operation (multi-head attention or FFN) is
    postprocessed with: `dropout -> add residual -> layernorm`. In the
    tensor2tensor code they suggest that learning is more robust when
    preprocessing each layer with layernorm and postprocessing with:
    `dropout -> add residual`. We default to the approach in the paper, but the
    tensor2tensor approach can be enabled by setting
    *args.encoder_normalize_before* to ``True``.
    Args:
        embed_dim: Embedding dimension
    """

    def __init__(self, embed_dim, num_heads=4, attn_dropout=0.1, relu_dropout=0.1, res_dropout=0.1,
                 attn_mask=False):
        super().__init__()
        self.embed_dim = embed_dim# 输入维度（与上层一致）
        self.num_heads = num_heads #多头注意力的头数
        
        # 1. 多头注意力模块（核心：建模依赖关系）
        self.self_attn = MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            attn_dropout=attn_dropout
        )
        self.attn_mask = attn_mask# 注意力掩码（跨模态/自注意力共用）

         # 2. Dropout配置（正则化）
        self.relu_dropout = relu_dropout
        self.res_dropout = res_dropout
        self.normalize_before = True# 3. 归一化顺序

        # 4. 前馈网络（FFN，增强模型非线性表达能力）
        self.fc1 = Linear(self.embed_dim, 4*self.embed_dim)   # The "Add & Norm" part in the paper # 升维（4倍，常用配置）
        self.fc2 = Linear(4*self.embed_dim, self.embed_dim)# 降维（回到原维度）
        self.layer_norms = nn.ModuleList([LayerNorm(self.embed_dim) for _ in range(2)])# 5. 层归一化（2个：分别对应注意力模块和前馈模块）

    def forward(self, x, x_k=None, x_v=None):
        """
        Args:
            x (Tensor): input to the layer of shape `(seq_len, batch, embed_dim)`
            encoder_padding_mask (ByteTensor): binary ByteTensor of shape
                `(batch, src_len)` where padding elements are indicated by ``1``.
            x_k (Tensor): same as x
            x_v (Tensor): same as x
        Returns:
            encoded output of shape `(batch, src_len, embed_dim)`
        """
        # -------------------------- 第一步：多头注意力模块 --------------------------
        residual = x# 残差连接：保存原始输入（用于后续相加，缓解梯度消失）
        x = self.maybe_layer_norm(0, x, before=True)# 前归一化（若启用）
        mask = buffered_future_mask(x, x_k) if self.attn_mask else None # 生成注意力掩码（若启用，如时序数据的未来掩码）
        if x_k is None and x_v is None:# 自注意力：Query=Key=Value=x
            x, _ = self.self_attn(query=x, key=x, value=x, attn_mask=mask)
        else:# 跨模态注意力：Query=x，Key=x_k，Value=x_v（先对Key/Value做前归一化）
            x_k = self.maybe_layer_norm(0, x_k, before=True)
            x_v = self.maybe_layer_norm(0, x_v, before=True) 
            x, _ = self.self_attn(query=x, key=x_k, value=x_v, attn_mask=mask)
        x = F.dropout(x, p=self.res_dropout, training=self.training)
        x = residual + x# 残差连接：原始输入 + 注意力输出（dropout后）
        x = self.maybe_layer_norm(0, x, after=True)# 后归一化（若启用）

        # -------------------------- 第二步：前馈网络模块 --------------------------
        residual = x# 残差连接：保存注意力模块输出
        x = self.maybe_layer_norm(1, x, before=True)
       # 前馈计算：升维→ReLU激活→dropout→降维
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.relu_dropout, training=self.training)
        x = self.fc2(x)

        x = F.dropout(x, p=self.res_dropout, training=self.training)
        x = residual + x# 残差连接：注意力输出 + 前馈输出（dropout后）
        x = self.maybe_layer_norm(1, x, after=True)
        return x

     #根据normalize_before配置，实现 “前归一化” 或 “后归一化”：
    def maybe_layer_norm(self, i, x, before=False, after=False):
        assert before ^ after# 确保before和after互斥（只能二选一） 这里的 ^ 是异或（XOR）操作符
        if after ^ self.normalize_before:# after=True且normalize_before=False → 后归一化；after=False且normalize_before=True → 前归一化
            return self.layer_norms[i](x)
        else:
            return x

 #生成负无穷掩码 
def fill_with_neg_inf(t):
    """FP16-compatible function that fills a tensor with -inf."""
    return t.float().fill_(float('-inf')).type_as(t)#用于构建 “未来时序掩码”（屏蔽未来信息，如文本处理中不能看到后面的词）

#生成未来时序掩码
def buffered_future_mask(tensor, tensor2=None):
    dim1 = dim2 = tensor.size(0)# 默认Query和Key的时序长度相同
    if tensor2 is not None:
        dim2 = tensor2.size(0)# 若Key来自另一模态，取Key的时序长度

    # 生成上三角矩阵（对角线以上为-∞，对角线及以下为0），屏蔽未来信息
    future_mask = torch.triu(fill_with_neg_inf(torch.ones(dim1, dim2)), 1+abs(dim2-dim1))
    if tensor.is_cuda:
        future_mask = future_mask.to(tensor.device)# 若输入在GPU，掩码也移到GPU
    return future_mask[:dim1, :dim2]


#自定义线性层（ Xavier 初始化）
def Linear(in_features, out_features, bias=True):
    m = nn.Linear(in_features, out_features, bias)
    nn.init.xavier_uniform_(m.weight)# Xavier初始化（使输入输出方差一致，缓解梯度消失）
    if bias:
        nn.init.constant_(m.bias, 0.)# 偏置初始化为0
    return m

#封装 PyTorch 原生nn.LayerNorm，统一接口，方便后续修改
def LayerNorm(embedding_dim):
    m = nn.LayerNorm(embedding_dim)
    return m


if __name__ == '__main__':
    encoder = TransformerEncoder(300, 4, 2)
    x = torch.tensor(torch.rand(20, 2, 300))
    print(encoder(x).shape)
