import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ===== Depthwise Separable Conv1d =====
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        # 添加残差连接支持
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        
        # 如果输入输出通道数相同，添加残差连接
        if residual.shape[1] == x.shape[1]:
            x += residual
        return self.relu(x)


# ===== 多尺度卷积模块（轻量化） =====
class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv3 = DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv5 = DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size=5, padding=2)
        self.conv7 = DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size=7, padding=3)
        # 添加注意力机制来融合多尺度特征
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_channels * 3, out_channels * 3 // 4, 1),
            nn.ReLU(),
            nn.Conv1d(out_channels * 3 // 4, out_channels * 3, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x3 = self.conv3(x)
        x5 = self.conv5(x)
        x7 = self.conv7(x)
        multi_scale = torch.cat([x3, x5, x7], dim=1)  # [B, 3*out_channels, L]
        
        # 应用通道注意力
        attention_weights = self.attention(multi_scale)
        out = multi_scale * attention_weights
        
        return out


# ===== 跨导联注意力（LeadFormer，Nystrom-like 简化） =====
class LeadFormer(nn.Module):
    def __init__(self, embed_dim, num_heads=2, landmark_dim=64):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.landmark_dim = landmark_dim
        # 增加多头注意力支持
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape
        Q = self.q_proj(x)    # [B,L,C]
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 多头注意力
        Q = Q.view(B, L, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, num_heads, L, C//num_heads]
        K = K.view(B, L, self.num_heads, C // self.num_heads).transpose(1, 2)
        V = V.view(B, L, self.num_heads, C // self.num_heads).transpose(1, 2)

        # Nystrom-like approximate with landmarks (uniform sampling)
        landmark_count = min(self.landmark_dim, L)
        if landmark_count <= 0:
            return self.norm(x)  # corner case

        step = max(1, L // landmark_count)
        landmark_idx = torch.arange(0, L, step, device=x.device)[:landmark_count]  # [landmark_count]
        K_landmark = K[:, :, landmark_idx, :]  # [B, num_heads, landmark_count, C//num_heads]
        V_landmark = V[:, :, landmark_idx, :]  # [B, num_heads, landmark_count, C//num_heads]

        attn = torch.matmul(Q, K_landmark.transpose(-2, -1)) / math.sqrt(C // self.num_heads)  # [B, num_heads, L, landmark_count]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V_landmark)  # [B, num_heads, L, C//num_heads]
        
        # 合并多头
        out = out.transpose(1, 2).contiguous().view(B, L, C)  # [B, L, C]
        out = self.out_proj(out)

        return self.norm(out + x)


# ===== 时频 Transformer（TF-Trans 极简） =====
class TFTransformer(nn.Module):
    def __init__(self, embed_dim, depth=2):  # 增加深度
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim * 2),
                nn.GELU(),
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Dropout(0.1)
            ]) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: [B, L, C]
        for norm, linear1, act, linear2, dropout in self.layers:
            res = x
            x = norm(x)
            x = linear1(x)
            x = act(x)
            x = linear2(x)
            x = dropout(x)
            x = x + res
        return self.norm(x)


# ===== KANLinear & KAN 简化版 =====
class KANLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))

        self.gate_weight = nn.Parameter(torch.ones(out_features, in_features))
        # 注册 prune_mask 为 buffer (float)，随 model.to(device) 移动
        self.register_buffer("prune_mask", torch.ones_like(self.base_weight))

        # 可选 bias
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        # 添加BatchNorm提高稳定性
        self.bn = nn.BatchNorm1d(out_features)

    def forward(self, x):
        # x: [B, in_features] 或 [..., in_features]
        w = self.base_weight * self.gate_weight * self.prune_mask  # all float, same device as base_weight
        x = F.linear(x, w, self.bias)
        if x.dim() > 2:
            # 如果是3D张量，需要调整维度进行BN
            x = x.transpose(1, 2)
            x = self.bn(x)
            x = x.transpose(1, 2)
        else:
            x = self.bn(x)
        return x

    @torch.no_grad()
    def prune_small_connections(self, threshold=0.1):
        # 根据 gate_weight 剪枝（按绝对值）
        mask = (self.gate_weight.abs() > threshold).to(self.prune_mask.dtype)
        # mask shape matches prune_mask
        self.prune_mask.copy_(mask)


class KAN(nn.Module):
    def __init__(self, layers_hidden):
        super().__init__()
        assert len(layers_hidden) >= 2, "layers_hidden must have at least 2 elements"
        self.layers = nn.ModuleList([KANLinear(layers_hidden[i], layers_hidden[i+1]) for i in range(len(layers_hidden)-1)])
        # 在KAN层之间添加Dropout
        self.dropouts = nn.ModuleList([nn.Dropout(0.1) for _ in range(len(layers_hidden)-2)])

    def forward(self, x):
        # x: [B, dim]
        for i, layer in enumerate(self.layers):
            residual = x
            x = layer(x)
            # 只有当尺寸匹配才做残差
            if x.shape == residual.shape:
                x = x + residual
            # 在非最后一层后添加激活函数和dropout
            if i < len(self.layers) - 1:
                x = F.gelu(x)  # 使用GELU激活函数
                x = self.dropouts[i](x)
        return x

    def prune_small_connections(self, threshold=0.1):
        for layer in self.layers:
            layer.prune_small_connections(threshold)


# ===== 轻量化 ECG_KAN 模型（主版本 + 更轻量版） =====
class ECG_KAN(nn.Module):
    def __init__(self, kan_layers=[256, 128, 64], num_leads=12, embed_dim=64, num_classes=6):  # 增加模型容量
        super().__init__()
        # 多尺度卷积输出通道 = 3 * embed_dim
        self.msconv = MultiScaleConv(num_leads, embed_dim)
        msconv_out_channels = embed_dim * 3

        # 跨导联注意力 + 时频 Transformer
        self.leadformer = LeadFormer(msconv_out_channels, num_heads=4, landmark_dim=64)  # 增强注意力
        self.tftrans = TFTransformer(msconv_out_channels, depth=2)

        # 新增 Conv1d + AdaptiveMaxPool1d 层替代直接 GAP
        self.feature_extractor = nn.Sequential(
            DepthwiseSeparableConv1d(msconv_out_channels, msconv_out_channels // 2, kernel_size=3, padding=1),
            nn.Dropout(0.1),
            nn.Conv1d(msconv_out_channels // 2, msconv_out_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(msconv_out_channels // 2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(16),  # 保持部分时序信息
            nn.Conv1d(msconv_out_channels // 2, msconv_out_channels // 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(msconv_out_channels // 4),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )

        # 全局池化后投影到 KAN 输入维度
        self.projection = nn.Linear(msconv_out_channels // 4, kan_layers[0])
        self.kan = KAN(kan_layers)

        self.classifier = nn.Linear(kan_layers[-1], num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # 支持两种输入格式：
        # 1) [B, C, L] (12-lead ECG: C=num_leads)
        # 2) [B, N] 展平 -> reshape 成 [B, 12, L]
        if x.dim() == 2:
            batch_size = x.size(0)
            x = x.view(batch_size, 12, -1)  # 用户保证原始长度正确
        # x: [B, C, L]
        x = self.msconv(x)            # [B, 3*embed_dim, L]
        x = x.permute(0, 2, 1)        # [B, L, C]
        x = self.leadformer(x)        # [B, L, C]
        x = self.tftrans(x)           # [B, L, C]
        x = x.permute(0, 2, 1)        # [B, C, L]
        # 使用 Conv1d + AdaptiveMaxPool1d 提取特征
        x = self.feature_extractor(x) # [B, C//4, 1]
        x = x.squeeze(-1)             # [B, C//4]
        x = self.dropout(x)
        x = F.gelu(self.projection(x))# [B, kan_in]
        x = self.kan(x)               # [B, kan_out]
        out = self.classifier(x)      # [B, num_classes]
        return out


class ECG_KAN_Lite(nn.Module):
    def __init__(self, kan_layers=[128, 64, 32], num_leads=12, embed_dim=64, num_classes=4):  # 增强轻量版
        super().__init__()
        # 仅使用 3 和 5 两个尺度以减小计算
        self.conv3 = DepthwiseSeparableConv1d(num_leads, embed_dim, kernel_size=3, padding=1)
        self.conv5 = DepthwiseSeparableConv1d(num_leads, embed_dim, kernel_size=5, padding=2)
        self.bn = nn.BatchNorm1d(embed_dim * 2)

        ms_out = embed_dim * 2
        self.leadformer = LeadFormer(ms_out, num_heads=2, landmark_dim=64)
        self.tftrans = TFTransformer(ms_out, depth=2)
        
        # 新增 Conv1d + AdaptiveMaxPool1d 层替代直接 GAP
        self.feature_extractor = nn.Sequential(
            DepthwiseSeparableConv1d(ms_out, ms_out // 2, kernel_size=3, padding=1),
            nn.Dropout(0.1),
            nn.Conv1d(ms_out // 2, ms_out // 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(ms_out // 4),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )

        self.projection = nn.Linear(ms_out // 4, kan_layers[0])
        self.kan = KAN(kan_layers)
        self.classifier = nn.Linear(kan_layers[-1], num_classes)

        self.drop = nn.Dropout(0.3)
        
    def forward(self, x):
        if x.dim() == 2:
            batch_size = x.size(0)
            x = x.view(batch_size, 12, -1)
        x3 = self.conv3(x)
        x5 = self.conv5(x)
        x = torch.cat([x3, x5], dim=1)
        x = self.bn(x)
        x = x.permute(0, 2, 1)
        x = self.leadformer(x)
        x = self.tftrans(x)
        x = x.permute(0, 2, 1)        # [B, C, L]
        # 使用 Conv1d + AdaptiveMaxPool1d 提取特征
        x = self.feature_extractor(x) # [B, C//4, 1]
        x = x.squeeze(-1)             # [B, C//4]
        x = F.gelu(self.projection(x))
        x = self.drop(self.kan(x))
        out = self.classifier(x)
        return out