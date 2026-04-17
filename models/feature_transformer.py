import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import torch.nn.functional as F
# from mamba_ssm import Mamba
from math import sqrt


class MultiFusion(nn.Module):
    def __init__(self, hidden_feats:int =1280, num_heads:int =4, dropout: float=0.2):
        super(MultiFusion, self).__init__()

        dim_k = hidden_feats * num_heads
        dim_v = hidden_feats * num_heads
        dim_in = hidden_feats
        assert dim_k % num_heads == 0 and dim_v % num_heads == 0, "dim_k and dim_v must be multiple of num_heads"
        self.dim_in = dim_in
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.num_heads = num_heads
        self.linear_q = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_k = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_v = nn.Linear(dim_in, dim_v, bias=False)
        self._norm_fact = 1 / sqrt(dim_k // num_heads)
        self.norm_layer = nn.LayerNorm((hidden_feats - 2) * self.num_heads)
        self.conv = nn.Sequential(
            nn.Conv2d(num_heads, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # self.conv = nn.Sequential(
        #     # 第一层
        #     nn.Conv2d(num_heads, 16, kernel_size=3, padding=1),
        #     nn.BatchNorm2d(16),
        #     nn.ReLU(),
        #
        #     # 第二层 (加深)
        #     nn.Conv2d(16, 8, kernel_size=3, padding=1),
        #     nn.BatchNorm2d(8),
        #     nn.ReLU(),
        #
        #     # 输出层
        #     nn.Conv2d(8, 4, kernel_size=3),
        #     nn.ReLU(),
        #     nn.Dropout(dropout)
        # )


    def forward(self, x):
        batch, n, dim_in = x.shape
        assert dim_in == self.dim_in
        nh = self.num_heads
        dk = self.dim_k // nh  # dim_k of each head
        dv = self.dim_v // nh  # dim_v of each head
        q = self.linear_q(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        k = self.linear_k(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        v = self.linear_v(x).reshape(batch, n, nh, dv).transpose(1, 2)  # (batch, nh, n, dv)
        dist = torch.matmul(q, k.transpose(2, 3)) * self._norm_fact  # batch, nh, n, n
        dist = torch.softmax(dist, dim=-1)  # batch, nh, n, n
        att = torch.matmul(dist, v)
        out = self.conv(att)
        return out


class FeatureExtractor(nn.Module):
    def __init__(self, d_model, nhead=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        # 定义一个可学习的查询向量
        self.query = nn.Parameter(torch.randn(1, 1, d_model))

    def forward(self, x):
        # x: (batch_size, 4, d_model)
        batch_size = x.size(0)
        q = self.query.expand(batch_size, -1, -1)  # (batch_size, 1, d_model)

        # Cross Attention: 用 Q 去提取 x 中的信息
        attn_out, _ = self.attn(q, x, x)
        return attn_out.squeeze(1)  # (batch_size, d_model)


class ConvFeatureExtractor(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # 输入维度: (B, 4, D) -> 卷积需要 (B, D, 4)
        # kernel_size=3 可以覆盖 [底物, 酶, 文本] 或 [酶, 文本, 产物] 的局部组合
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=1) # 1x1 卷积进一步融合
        )

    def forward(self, x):
        # x: (B, 4, D)
        x = x.transpose(1, 2)  # 变为 (B, D, 4)
        x = self.conv(x)
        x = x.transpose(1, 2)  # 还原 (B, 4, D)
        return x


class MultiScaleConv(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model // 2, kernel_size=1)
        self.conv2 = nn.Conv1d(d_model, d_model // 2, kernel_size=3, padding=1)

    def forward(self, x):
        x = x.transpose(1, 2)
        out1 = self.conv1(x)
        out2 = self.conv2(x)
        out = torch.cat([out1, out2], dim=1)  # 拼接不同尺度的特征
        return out.transpose(1, 2)


class HybridExtractor(nn.Module):
    def __init__(self, d_model, nhead=8):
        super().__init__()
        # 局部特征提取
        self.conv = ConvFeatureExtractor(d_model)
        # self.conv = MultiScaleConv(d_model)
        # 全局特征提取
        self.attn = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True
        )

    def forward(self, x):
        # x: (B, 4, D)
        # 1. Conv1d 提取局部关联
        conv_feat = x.transpose(1, 2)
        conv_feat = torch.relu(self.conv(conv_feat))
        conv_feat = conv_feat.transpose(1, 2)

        # 2. 残差连接 + Transformer
        x = x + conv_feat
        combined_feat = self.attn(x)

        return combined_feat.mean(dim=1)  # 最终特征向量


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5):
        super(PositionalEncoding, self).__init__()

        self.position = nn.Parameter(torch.randn(max_len, 1, d_model)) # 4 * 1 * 1280 -> 5 * 1 * 1280
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.position)

    def forward(self, x):
        length = x.size(0)
        out = x + self.position[:length, :]
        return out


class FeatureTransformerModel(nn.Module):
    def __init__(self, ninp, nhead, nhid, nlayers, nout, dropout=0.1):
        super(FeatureTransformerModel, self).__init__()

        self.model_type = 'Transformer'
        self.src_mask = None
        self.pos_encoder = PositionalEncoding(ninp)
        encoder_layers = TransformerEncoderLayer(ninp, nhead, nhid, dropout)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        self.decoder = nn.Linear(ninp, nout)

        # conv
        self.conv = ConvFeatureExtractor(ninp)
        # self.conv = MultiScaleConv(ninp)

        self.init_weights()

    # No mask in fact
    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def init_weights(self):
        initrange = 0.1
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src):
        conv_feat = torch.relu(self.conv(src))
        src = src + conv_feat
        # self-attention
        src = src.permute(1, 0, -1)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, self.src_mask)
        output = self.decoder(output)
        output = output.permute(1, 0, -1)
        return output


# class MambaFusionBlock(nn.Module):
#     def __init__(self, d_model=1280, d_state=16, d_conv=4, expansion=2):
#         super().__init__()
#         # 1. Mamba 核心层 (替代 Self-Attention)
#         self.mamba = Mamba(
#             d_model=d_model,  # 模型维度
#             d_state=d_state,  # SSM 状态维度
#             d_conv=d_conv,  # 局部卷积宽度
#             expand=expansion  # 扩展因子
#         )
#         self.norm1 = nn.RMSNorm(d_model)
#
#         # Feed-Forward 层 (类似 Transformer 的 MLP)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, d_model * expansion),
#             nn.SiLU(),
#             nn.Linear(d_model * expansion, d_model)
#         )
#         self.norm2 = nn.RMSNorm(d_model)
#
#     def forward(self, x):
#         # x shape: (batch, seq_len, d_model)
#         # 第一阶段：SSM 特征交互
#         x = x + self.mamba(self.norm1(x))
#         # 第二阶段：非线性投影
#         x = x + self.ffn(self.norm2(x))
#
#         return x
#
#
# class MambaFusionTransformer(nn.Module):
#     def __init__(self, d_model, n_layers=4):
#         super().__init__()
#         self.layers = nn.ModuleList([
#             MambaFusionBlock(d_model) for _ in range(n_layers)
#         ])
#
#     def forward(self, x):
#         # 通过 Mamba 层进行深度融合
#         for layer in self.layers:
#             x = layer(x)
#
#         return x


class CrossAttention(nn.Module):
    def __init__(self, feature_dim, dim_key, dim_query):
        super(CrossAttention, self).__init__()
        self.key = nn.Linear(feature_dim, dim_key, bias=False)
        self.query = nn.Linear(feature_dim, dim_query, bias=False)
        self.value = nn.Linear(feature_dim, feature_dim, bias=False)

    def forward(self, A, B, C):
        QA = self.query(A.transpose(0, 1))
        QB = self.query(B.transpose(0, 1))
        QC = self.query(C.transpose(0, 1))

        KA = self.key(A.transpose(0, 1))
        KB = self.key(B.transpose(0, 1))
        KC = self.key(C.transpose(0, 1))

        VA = self.value(A.transpose(0, 1))
        VB = self.value(B.transpose(0, 1))
        VC = self.value(C.transpose(0, 1))

        attention_weights_AB = F.softmax(QA.bmm(KB.transpose(-2, -1)), dim=-1)
        attention_weights_BC = F.softmax(QB.bmm(KC.transpose(-2, -1)), dim=-1)
        attention_weights_CA = F.softmax(QC.bmm(KA.transpose(-2, -1)), dim=-1)

        output_A = attention_weights_AB.bmm(VB).transpose(0, 1)
        output_B = attention_weights_BC.bmm(VC).transpose(0, 1)
        output_C = attention_weights_CA.bmm(VA).transpose(0, 1)

        return output_A, output_B, output_C


class FusionCrossAttention(nn.Module):
    def __init__(self, feature_dim, dim_key, dim_query, fusion_dim):
        super(FusionCrossAttention, self).__init__()
        self.cross_attention = CrossAttention(feature_dim, dim_key, dim_query)

        self.fusion = nn.Linear(feature_dim * 3, fusion_dim)

    def forward(self, A, B, C):
        output_A, output_B, output_C = self.cross_attention(A, B, C)

        # 将三者在第一维度进行拼接
        concat_output = torch.cat([output_A, output_B, output_C], 0)

        # 通过全连接层进行特征整合
        fusion_output = self.fusion(concat_output)

        return fusion_output


if __name__ == '__main__':
    # models = FeatureTransformerModel(ninp=512, nhead=8, nhid=2048, nlayers=6, nout=10)
    # models = MambaFusionTransformer(d_model=1280, n_layers=2).to("cuda")
    model = MultiFusion(num_heads=8).to('cuda')
    # (Batch_size, Sequence_length, Latent_dimension)
    input = torch.rand(32, 4, 1280).to("cuda")

    print(input.shape)

    output = model(input)

    assert output.shape == (32, 4, 1280), "Output shape doesn't match expected shape!"

