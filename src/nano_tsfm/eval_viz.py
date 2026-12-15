"""Zero-shot 评测（MASE / WQL / 80% 区间覆盖率）与预测区间可视化。"""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nano_tsfm.losses import compute_mase, compute_wql
from nano_tsfm.model import NanoTSFM


@torch.no_grad()
def evaluate_zero_shot(
    model: NanoTSFM,
    val_hist: torch.Tensor,
    val_future: torch.Tensor,
    val_periods: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[Dict[str, float], torch.Tensor]:
    """在固定验证集上跑滚动 Zero-shot 推理，返回各项指标与全部预测张量。"""
    model.eval()
    horizon = val_future.shape[1]
    preds_list = []

    for start in range(0, val_hist.shape[0], batch_size):
        batch_hist = val_hist[start : start + batch_size].to(device)
        batch_pred = model.forecast(batch_hist, horizon=horizon).cpu()
        preds_list.append(batch_pred)

    preds = torch.cat(preds_list, dim=0)  # [N, H, K]
    median = preds[..., model.median_idx]

    # 1. 对比最简单“照抄上一个点”的 MASE
    mase_naive1 = compute_mase(median, val_future, val_hist, seasonality=1)

    # 2. 对比“照抄上一真实周期（Seasonal Naive）”的严格 MASE
    seasonal_mases = []
    for i in range(val_hist.shape[0]):
        s = int(val_periods[i])
        val = compute_mase(median[i : i + 1], val_future[i : i + 1], val_hist[i : i + 1], seasonality=s)
        if not np.isnan(val):
            seasonal_mases.append(val)
    mase_seasonal = float(np.mean(seasonal_mases)) if seasonal_mases else float("nan")

    # 3. 概率分布误差 WQL
    wql = compute_wql(preds, val_future, model.quantiles)

    # 4. [10%, 90%] 预测区间的实际覆盖率（理想值约 80%）
    q_low = preds[..., 0]
    q_high = preds[..., -1]
    cov80 = float(((val_future >= q_low) & (val_future <= q_high)).float().mean().item())

    metrics = {
        "mase_naive1": mase_naive1,
        "mase_seasonal": mase_seasonal,
        "wql": wql,
        "cov80": cov80,
    }
    return metrics, preds


def plot_forecast_gallery(
    val_hist: torch.Tensor,
    val_future: torch.Tensor,
    preds: torch.Tensor,
    quantiles,
    save_path: str | Path,
    step: int,
    metrics: Dict[str, float],
    num_plots: int = 4,
    show_hist_len: int = 128,
) -> Path:
    """绘制 2x2 预测对比图（使用英文图例避免 Colab Linux 缺中文字体出现方框）。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n_show = min(num_plots, val_hist.shape[0])
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), dpi=130)
    axes = axes.flatten()

    med_idx = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))
    has_inner = len(quantiles) >= 5

    for idx in range(4):
        ax = axes[idx]
        if idx >= n_show:
            ax.axis("off")
            continue

        hist = val_hist[idx, -show_hist_len:].numpy()
        fut = val_future[idx].numpy()
        pred = preds[idx].numpy()  # [H, K]

        t_hist = np.arange(-len(hist), 0)
        t_fut = np.arange(0, len(fut))

        ax.plot(t_hist, hist, color="#4B5563", linewidth=1.4, label="History")
        ax.plot(t_fut, fut, color="#111827", linestyle="--", linewidth=1.6, label="Ground Truth")
        ax.plot(t_fut, pred[:, med_idx], color="#2563EB", linewidth=1.8, label="Median (q50)")
        ax.fill_between(
            t_fut,
            pred[:, 0],
            pred[:, -1],
            color="#93C5FD",
            alpha=0.35,
            label=f"Band (q{int(quantiles[0]*100)}-q{int(quantiles[-1]*100)})",
        )
        if has_inner:
            ax.fill_between(
                t_fut,
                pred[:, 1],
                pred[:, -2],
                color="#3B82F6",
                alpha=0.25,
                label=f"Inner (q{int(quantiles[1]*100)}-q{int(quantiles[-2]*100)})",
            )
        ax.axvline(0, color="#DC2626", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.set_title(f"Unseen Series #{idx + 1}", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    fig.suptitle(
        f"Nano-TSFM Zero-Shot Forecast (Step {step}) | "
        f"MASE(seasonal)={metrics['mase_seasonal']:.3f} | "
        f"WQL={metrics['wql']:.3f} | 80% Cov={metrics['cov80']*100:.1f}%",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path
