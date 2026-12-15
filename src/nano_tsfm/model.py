"""核心模型：Patch + Causal Decoder-only (RMSNorm / RoPE / SwiGLU / SDPA) + 单调分位数头。

每一块组件都严格对应我们梳理过的 5 个数学推导，代码注释清晰，方便小白对照阅读。
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_tsfm.config import ModelConfig


# =========================================================
# 1. 前缀因果归一化（推导一：尺度不变性 + 绝对不偷看未来）
# =========================================================
def causal_prefix_norm(
    y: torch.Tensor, norm_len: int, eps: float = 1e-5, clip_val: float = 50.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """仅使用前缀 [0 : norm_len] 内的有效观测点计算均值与标准差（绝不偷看未来）。

    Args:
        y:        [B, L] 原始时间序列，允许包含 NaN 缺失值。
        norm_len: 用于统计均值和标准差的前缀长度（通常为 norm_patches * p_in）。
        eps:      防止除零的极小常数。
        clip_val: 防止首段近似平直导致后续数值爆炸的安全护栏（正常序列远小于 50）。

    Returns:
        y_norm: [B, L] 缩放后的序列（缺失位置已置 0）。
        valid:  [B, L] 有效观测掩码（1.0=有效, 0.0=缺失）。
        mu:     [B, 1] 用于反变换的均值。
        sigma:  [B, 1] 用于反变换的标准差。
    """
    prefix_len = min(norm_len, y.shape[1])
    valid = (~torch.isnan(y)).to(dtype=y.dtype)
    y0 = torch.nan_to_num(y[:, :prefix_len], nan=0.0)
    v0 = valid[:, :prefix_len]

    cnt0 = v0.sum(dim=1, keepdim=True)
    has_obs = cnt0 > 0
    safe_cnt = cnt0.clamp(min=1.0)

    mu = torch.where(has_obs, (y0 * v0).sum(dim=1, keepdim=True) / safe_cnt, torch.zeros_like(cnt0))
    var = torch.where(
        has_obs,
        (((y0 - mu) * v0) ** 2).sum(dim=1, keepdim=True) / safe_cnt,
        torch.ones_like(cnt0),
    )

    # 兜底：若某条样本开头 prefix_len 全是左填充 NaN，则从它首个有效观测点开始取 prefix_len 统计尺子
    if not has_obs.all():
        for b in torch.where(~has_obs.squeeze(1))[0].tolist():
            nz = torch.nonzero(valid[b], as_tuple=False)
            if len(nz) > 0:
                s = int(nz[0].item())
                yb = torch.nan_to_num(y[b, s : s + prefix_len], nan=0.0)
                vb = valid[b, s : s + prefix_len]
                cb = vb.sum().clamp(min=1.0)
                mb = (yb * vb).sum() / cb
                vr = (((yb - mb) * vb) ** 2).sum() / cb
                mu[b, 0] = mb
                var[b, 0] = vr

    # 若前缀恰好为常数（方差为 0），则标准差回退为 1.0，避免后续突变被无限放大
    sigma = torch.where(var > 0, torch.sqrt(var + eps), torch.ones_like(var))

    y_norm = torch.nan_to_num((y - mu) / sigma, nan=0.0) * valid
    if clip_val is not None:
        y_norm = y_norm.clamp(-clip_val, clip_val)
    return y_norm, valid, mu, sigma


# =========================================================
# 2. 现代 Llama/TimesFM 风格基础组件
# =========================================================
class RMSNorm(nn.Module):
    """均方根归一化：比传统 LayerNorm 更轻量、在 BF16 下更稳。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


class ResidualBlock(nn.Module):
    """输入/输出残差投影块：非线性 MLP + 线性直通近路。"""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class SwiGLU(nn.Module):
    """门控前馈网络（现代 LLM 标配，同等参数量下表达力更强）。"""

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        # 按 8/3 * d_model 对齐到 64 的倍数，兼顾 GPU Tensor Core 效率
        hidden = int(d_model * 8 / 3)
        hidden = max(64, ((hidden + 63) // 64) * 64)
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """旋转位置编码（推导二）：保证注意力只依赖相对时间间隔 (j - i)。

    Args:
        x: [B, Heads, N, d_k]
    """
    n_pos, d_k = x.shape[2], x.shape[3]
    # 角度一律用 float32 计算，避免 BF16 下长序列相位精度损失
    pos = torch.arange(n_pos, device=x.device, dtype=torch.float32).unsqueeze(1)
    freq = 1.0 / (10000.0 ** (torch.arange(0, d_k, 2, device=x.device, dtype=torch.float32) / d_k))
    angles = pos * freq  # [N, d_k/2]
    cos = angles.cos().to(dtype=x.dtype)
    sin = angles.sin().to(dtype=x.dtype)

    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1)
    return rotated.flatten(-2)


class CausalTransformerBlock(nn.Module):
    """单层因果 Decoder Block：Pre-RMSNorm + RoPE + FlashAttention(SDPA) + SwiGLU。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须能被 n_heads ({n_heads}) 整除")
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        if self.d_k % 2 != 0:
            raise ValueError(f"单头维度 d_k ({self.d_k}) 必须为偶数以支持 RoPE")

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x))
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        q = apply_rope(q)
        k = apply_rope(k)

        # PyTorch 内置 SDPA：在 Colab Pro (L4/A100) 上自动调用 FlashAttention，省显存且严格因果
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)
        x = x + self.resid_dropout(self.out_proj(attn_out))
        x = x + self.resid_dropout(self.ffn(self.norm2(x)))
        return x


# =========================================================
# 3. 主模型：NanoTSFM
# =========================================================
class NanoTSFM(nn.Module):
    """Patch + Causal Decoder-only + 单调分位数头 时序基础模型。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.p_in = cfg.p_in
        self.p_out = cfg.p_out
        self.norm_patches = max(1, cfg.norm_patches)
        self.quantiles = cfg.quantiles
        self.num_quantiles = len(cfg.quantiles)

        if self.p_out % self.p_in != 0:
            raise ValueError(f"为方便滚动续写，p_out ({self.p_out}) 应为 p_in ({self.p_in}) 的整数倍")

        # 找到最接近 0.5 的中位数下标，供滚动推理拼回历史使用
        self.median_idx = min(range(self.num_quantiles), key=lambda i: abs(self.quantiles[i] - 0.5))

        # 输入：[数值(p_in) + 缺失开关(p_in)] -> d_model
        self.input_proj = ResidualBlock(2 * cfg.p_in, cfg.d_model, cfg.d_model, dropout=cfg.dropout)
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(cfg.d_model, cfg.n_heads, dropout=cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # 输出：d_model -> 未来 p_out 步 × K 个分位数
        self.output_proj = ResidualBlock(
            cfg.d_model, cfg.d_model, cfg.p_out * self.num_quantiles, dropout=cfg.dropout
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, y_norm: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """训练与推理共用的前向传播（输入须已归一化，且长度是 p_in 的整数倍）。

        Args:
            y_norm: [B, L] 缩放后的历史输入（缺失处为 0）。
            valid:  [B, L] 有效掩码（1=有效, 0=缺失）。

        Returns:
            preds:  [B, N, p_out, K] 严格单调递增的多分位数预测（归一化尺度）。
        """
        B, L = y_norm.shape
        if L % self.p_in != 0:
            raise ValueError(f"输入长度 L={L} 必须是 p_in={self.p_in} 的整数倍")

        N = L // self.p_in
        patches = y_norm.view(B, N, self.p_in)
        missing_flag = (1.0 - valid).view(B, N, self.p_in)

        h = self.input_proj(torch.cat([patches, missing_flag], dim=-1))  # [B, N, D]
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)

        # 单调分位数头（推导四）：q_k = q_0 + sum(softplus(delta_j))，100% 杜绝分位数交叉
        raw = self.output_proj(h).view(B, N, self.p_out, self.num_quantiles)
        q0 = raw[..., :1]
        if self.num_quantiles == 1:
            return q0
        deltas = F.softplus(raw[..., 1:])
        preds = torch.cat([q0, q0 + torch.cumsum(deltas, dim=-1)], dim=-1)
        return preds

    @torch.no_grad()
    def forecast(self, y_hist: torch.Tensor, horizon: int) -> torch.Tensor:
        """零样本推理接口：支持任意长度的历史序列与任意预测步长 horizon。

        Args:
            y_hist:  [B, L_hist] 原始量纲历史序列（允许含 NaN，长度不要求整除 p_in）。
            horizon: 需要预测的未来步数。

        Returns:
            preds_raw: [B, horizon, K] 反变换回原始量纲的多分位数预测。
        """
        was_training = self.training
        self.eval()

        B, L = y_hist.shape
        # 若历史长度不能整除 p_in，在最左侧补 NaN（由缺失开关告知模型忽略）
        pad = (-L) % self.p_in
        if pad > 0:
            pad_nan = torch.full((B, pad), float("nan"), device=y_hist.device, dtype=y_hist.dtype)
            y_hist = torch.cat([pad_nan, y_hist], dim=1)

        norm_len = min(y_hist.shape[1], self.norm_patches * self.p_in)
        y_norm, valid, mu, sigma = causal_prefix_norm(y_hist, norm_len)
        ctx, ctx_v = y_norm, valid
        chunks = []

        n_rounds = math.ceil(horizon / self.p_out)
        for _ in range(n_rounds):
            preds = self.forward(ctx, ctx_v)             # [B, N, p_out, K]
            next_chunk = preds[:, -1]                    # 只取最后一块的预测 [B, p_out, K]
            chunks.append(next_chunk)

            # 取中位数（50% 线）拼回历史尾巴，继续下一轮续写
            median = next_chunk[..., self.median_idx]    # [B, p_out]
            ctx = torch.cat([ctx, median], dim=1)
            ctx_v = torch.cat([ctx_v, torch.ones_like(median)], dim=1)

        pred_norm = torch.cat(chunks, dim=1)[:, :horizon, :]  # [B, horizon, K]
        pred_raw = pred_norm * sigma.unsqueeze(-1) + mu.unsqueeze(-1)

        if was_training:
            self.train()
        return pred_raw
