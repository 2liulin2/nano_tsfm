"""损失函数与尺度无关 Zero-shot 评价指标（含阶段三蒸馏混合 Loss 预留接口）。"""

from typing import Sequence

import torch
import torch.nn.functional as F


def pinball_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    quantiles: Sequence[float],
) -> torch.Tensor:
    """带缺失掩码的多分位数 Pinball Loss（推导三）。

    Args:
        preds:      [B, N, p_out, K] 模型输出的分位数预测。
        targets:    [B, N, p_out]    未来真实值（归一化尺度）。
        valid_mask: [B, N, p_out]    有效目标掩码（1=有效, 0=缺失）。
        quantiles:  长度为 K 的分位点列表，如 (0.1, ..., 0.9)。
    """
    q = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype).view(1, 1, 1, -1)
    err = targets.unsqueeze(-1) - preds
    loss = torch.maximum(q * err, (q - 1.0) * err)  # [B, N, p_out, K]
    loss = loss.mean(dim=-1) * valid_mask           # [B, N, p_out]
    return loss.sum() / valid_mask.sum().clamp(min=1.0)


def distillation_loss(
    student_preds: torch.Tensor,
    teacher_preds: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    quantiles: Sequence[float],
    alpha: float = 0.5,
) -> torch.Tensor:
    """阶段三预留接口：混合真值 Pinball Loss + 老师分位数对齐 Huber Loss。

    Args:
        student_preds: [B, ..., K] 学生模型分位数输出。
        teacher_preds: [B, ..., K] 冻结老师模型（如 Chronos-Bolt / TimesFM）分位数输出。
        targets:       [B, ...]    真实未来值。
        valid_mask:    [B, ...]    有效掩码。
        quantiles:     分位点列表。
        alpha:         抄老师作业的权重（0=纯从 0 预训练，1=纯抄老师）。
    """
    sup_loss = pinball_loss(student_preds, targets, valid_mask, quantiles)
    kd_elem = F.smooth_l1_loss(student_preds, teacher_preds.detach(), reduction="none").mean(dim=-1)
    kd_loss = (kd_elem * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
    return (1.0 - alpha) * sup_loss + alpha * kd_loss


@torch.no_grad()
def compute_mase(
    preds_median: torch.Tensor,
    targets: torch.Tensor,
    history: torch.Tensor,
    seasonality: int = 1,
    eps: float = 1e-6,
) -> float:
    """计算尺度无关指标 MASE（Mean Absolute Scaled Error）。

    MASE < 1.0 说明模型打败了“照抄上一周期（Seasonal Naive）”基线！

    Args:
        preds_median: [B, H] 中位数点预测（原始量纲）。
        targets:      [B, H] 真实未来值（原始量纲）。
        history:      [B, L] 历史序列（原始量纲，用于计算朴素基线误差）。
        seasonality:  周期步长（不知道周期时取 1 即 Naive 随机游走基线）。
    """
    valid_t = (~torch.isnan(targets)).float()
    mae = (torch.nan_to_num((targets - preds_median).abs(), nan=0.0) * valid_t).sum(dim=1) / valid_t.sum(dim=1).clamp(min=1.0)

    s = max(1, min(seasonality, history.shape[1] - 1))
    diff = (history[:, s:] - history[:, :-s]).abs()
    valid_d = (~torch.isnan(diff)).float()
    naive_mae = (torch.nan_to_num(diff, nan=0.0) * valid_d).sum(dim=1) / valid_d.sum(dim=1).clamp(min=1.0)

    # 跳过历史完全为常数的退化序列
    valid_series = naive_mae > eps
    if not valid_series.any():
        return float("nan")
    mase_per_series = mae[valid_series] / naive_mae[valid_series]
    return float(mase_per_series.mean().item())


@torch.no_grad()
def compute_wql(
    preds: torch.Tensor,
    targets: torch.Tensor,
    quantiles: Sequence[float],
    eps: float = 1e-6,
) -> float:
    """计算加权分位数损失 WQL（Weighted Quantile Loss，越小越好，近似 CRPS）。

    Args:
        preds:   [B, H, K] 原始量纲分位数预测。
        targets: [B, H]    原始量纲真实未来值。
    """
    valid = (~torch.isnan(targets)).float()
    q = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype).view(1, 1, -1)
    err = torch.nan_to_num(targets, nan=0.0).unsqueeze(-1) - preds
    ql = 2.0 * torch.maximum(q * err, (q - 1.0) * err) * valid.unsqueeze(-1)
    denom = (torch.nan_to_num(targets.abs(), nan=0.0) * valid).sum().clamp(min=eps)
    return float((ql.sum(dim=(0, 1)) / denom).mean().item())
