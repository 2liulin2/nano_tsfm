"""阶段三：离线知识蒸馏训练脚本（不加载老师，100% 显存专供学生模型，T4 / L4 均飞速运行）。

核心 Loss 设计（两全其美）：
  1. 稠密因果真值 Pinball Loss（所有前缀位置同时监督，保持短/中/长上下文与滚动续写能力）
  2. 老师软标签对齐 SmoothL1 Loss（最后一块预测的 9 档分位数直接对齐 Chronos-Bolt-Base 软标签，
     快速吸收老师看遍百亿时间点学出的精准中位数与 10%~90% 不确定性校准！）

支持两种蒸馏模式：
  - 从头蒸馏（默认，不传 --init-from）：纯随机初始化 + 老师带飞
  - 热启动蒸馏（传 --init-from best.pt）：在阶段一/阶段二权重基础上吸收大厂老师经验并校准置信区间

用法示例：
  python scripts/train_distill.py \
      --config configs/distill_5m.yaml \
      --distill-cache-dir /content/nano_tsfm_cache/distill_cache \
      --output-dir /content/drive/MyDrive/nano_tsfm_outputs/phase3_distill_5m \
      --alpha 0.6 \
      --resume auto
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from nano_tsfm.config import load_config
from nano_tsfm.data.synthetic import build_synthetic_val_set
from nano_tsfm.eval_viz import evaluate_zero_shot, plot_forecast_gallery
from nano_tsfm.losses import pinball_loss
from nano_tsfm.model import NanoTSFM, causal_prefix_norm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import get_lr, save_checkpoint, set_seed


class OfflineDistillDataset(Dataset):
    """基于 memmap 的离线蒸馏题库数据集（极低内存占用，支持多进程高速乱序读取）。"""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.histories = np.load(self.cache_dir / "histories.npy", mmap_mode="r")
        self.futures = np.load(self.cache_dir / "futures.npy", mmap_mode="r")
        self.teacher_q = np.load(self.cache_dir / "teacher_quantiles.npy", mmap_mode="r")
        assert len(self.histories) == len(self.futures) == len(self.teacher_q)

    def __len__(self) -> int:
        return int(len(self.histories))

    def __getitem__(self, idx: int):
        h = torch.from_numpy(np.array(self.histories[idx], dtype=np.float32, copy=True))
        f = torch.from_numpy(np.array(self.futures[idx], dtype=np.float32, copy=True))
        tq = torch.from_numpy(np.array(self.teacher_q[idx], dtype=np.float32, copy=True))
        return h, f, tq


def compute_hybrid_distill_loss(
    model: NanoTSFM,
    hist: torch.Tensor,
    fut: torch.Tensor,
    teacher_q: torch.Tensor,
    alpha: float,
    quantiles,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算【稠密因果真值 Pinball Loss + 老师 9 分位数软标签对齐 Loss】并返回各项拆解。"""
    p_in, p_out = model.p_in, model.p_out
    B, C = hist.shape
    H = fut.shape[1]
    if C % p_in != 0:
        raise ValueError(f"蒸馏缓存历史长度 C={C} 必须能整除学生模型 p_in={p_in}")

    n_patches = C // p_in
    norm_patches = min(model.norm_patches, n_patches)

    full = torch.cat([hist, fut], dim=1)  # [B, C + H]
    full_norm, full_valid, mu, sigma = causal_prefix_norm(full, norm_patches * p_in)

    # 用完全同一把尺子 (mu, sigma) 缩放老师预测，确保师生在同一个数值空间对齐！
    tq_norm = torch.nan_to_num(
        (teacher_q - mu.unsqueeze(-1)) / sigma.unsqueeze(-1), nan=0.0
    ).clamp(-50.0, 50.0)  # [B, H, K]

    x_in = full_norm[:, :C]
    v_in = full_valid[:, :C]
    preds = model(x_in, v_in)  # [B, N, p_out, K]

    # 1. 稠密因果真值 Pinball Loss（若 p_out > H，在右侧补 0 并置 mask=0 屏蔽越界段）
    extra = max(0, p_out - H)
    if extra > 0:
        pad_z = torch.zeros((B, extra), device=full_norm.device, dtype=full_norm.dtype)
        tgt_seq = torch.cat([full_norm, pad_z], dim=1)
        val_seq = torch.cat([full_valid, pad_z], dim=1)
    else:
        tgt_seq, val_seq = full_norm, full_valid

    targets = tgt_seq[:, p_in : C + p_out].unfold(1, size=p_out, step=p_in)      # [B, N, p_out]
    t_valid = val_seq[:, p_in : C + p_out].unfold(1, size=p_out, step=p_in).clone()
    if norm_patches > 1:
        t_valid[:, : norm_patches - 1, :] = 0.0

    sup_loss = pinball_loss(preds, targets, t_valid, quantiles)

    # 2. 老师软标签对齐 Loss（学生最后一块预测的前 H 步 × 9 分位数 直接模仿老师！）
    horizon_len = min(H, p_out)
    student_h = preds[:, -1, :horizon_len, :]         # [B, H, K]
    teacher_h = tq_norm[:, :horizon_len, :]           # [B, H, K]
    kd_loss = F.smooth_l1_loss(student_h, teacher_h.detach(), beta=0.5)

    total = (1.0 - alpha) * sup_loss + alpha * kd_loss
    return total, sup_loss, kd_loss


def save_distill_loss_curve(history: list[dict], save_path: Path) -> None:
    if not history:
        return
    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=120)
    ax.plot(steps, [h["total_loss"] for h in history], color="#2563EB", linewidth=1.8, label="Total Loss")
    ax.plot(steps, [h["sup_loss"] for h in history], color="#10B981", linewidth=1.3, linestyle="--", label="Ground-Truth Pinball")
    ax.plot(steps, [h["kd_loss"] for h in history], color="#F59E0B", linewidth=1.3, linestyle=":", label="Teacher KD SmoothL1")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Nano-TSFM Offline Knowledge Distillation Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nano-TSFM 阶段三离线知识蒸馏训练")
    parser.add_argument("--config", type=str, required=True, help="学生模型 YAML 配置")
    parser.add_argument("--distill-cache-dir", type=str, required=True, help="离线蒸馏缓存目录")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖输出目录")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖训练步数")
    parser.add_argument("--alpha", type=float, default=0.6, help="老师软标签权重（0~1，默认 0.6）")
    parser.add_argument("--init-from", type=str, default=None, help="可选：从已有权重热启动（不填则从 0 蒸馏）")
    parser.add_argument("--resume", type=str, default=None, help="断点续训路径，填 'auto' 自动加载 latest.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps

    set_seed(cfg.seed)
    out_dir = Path(cfg.train.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.train.use_amp and device.type == "cuda")
    if use_amp and torch.cuda.is_bf16_supported():
        amp_dtype, use_scaler, amp_label = torch.bfloat16, False, "BF16"
    elif use_amp:
        amp_dtype, use_scaler, amp_label = torch.float16, True, "FP16"
    else:
        amp_dtype, use_scaler, amp_label = torch.float32, False, "FP32"

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Distill Env] 设备: {gpu_name} | 精度: {amp_label} | 蒸馏权重 alpha={args.alpha} | 输出: {out_dir}")

    model = NanoTSFM(cfg.model).to(device)
    print(f"[Student] 参数量: {model.count_parameters()/1e6:.2f}M ({model.count_parameters():,})")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, betas=(0.9, 0.95), weight_decay=cfg.train.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # 优先检查断点续训；若无续训再检查是否热启动
    start_step = 0
    best_mase = float("inf")
    resume_path = ckpt_dir / "latest.pt" if args.resume == "auto" else (Path(args.resume) if args.resume else None)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        best_mase = float(ckpt.get("best_mase", float("inf")))
        print(f"[Resume] 从 {resume_path} 恢复蒸馏训练 (step={start_step}, best_mase={best_mase:.4f})")
    elif args.init_from and Path(args.init_from).exists():
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state"])
        print(f"[WarmStart] 已加载初始权重 {args.init_from}，在此基础上进行大厂老师蒸馏校准！")
    else:
        print("[FromScratch] 随机初始化学生模型，从 0 开始接受大厂老师蒸馏！")

    ds = OfflineDistillDataset(args.distill_cache_dir)
    loader = DataLoader(
        ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.train.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"[Distill Cache] 已加载离线老师题库: {len(ds):,} 条样本")

    val_hist, val_future, val_periods = build_synthetic_val_set(
        n_samples=cfg.data.val_samples,
        context_len=cfg.data.val_context_len,
        horizon=cfg.data.val_horizon,
        p_in=cfg.model.p_in,
        seed=cfg.seed + 99999,
    )

    history_log: list[dict] = []
    acc_total, acc_sup, acc_kd = 0.0, 0.0, 0.0
    t0 = time.time()
    data_iter = iter(loader)

    model.train()
    for step in range(start_step + 1, cfg.train.max_steps + 1):
        try:
            hist_b, fut_b, tq_b = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            hist_b, fut_b, tq_b = next(data_iter)

        lr = get_lr(step - 1, cfg.train.max_steps, cfg.train.lr, cfg.train.min_lr, cfg.train.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        hist_b = hist_b.to(device, non_blocking=True)
        fut_b = fut_b.to(device, non_blocking=True)
        tq_b = tq_b.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss, sup_l, kd_l = compute_hybrid_distill_loss(
                model, hist_b, fut_b, tq_b, alpha=args.alpha, quantiles=cfg.model.quantiles
            )

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()

        acc_total += float(loss.item())
        acc_sup += float(sup_l.item())
        acc_kd += float(kd_l.item())

        if step % cfg.train.log_every == 0 or step == 1:
            denom = 1 if step == 1 else cfg.train.log_every
            t_avg, s_avg, k_avg = acc_total / denom, acc_sup / denom, acc_kd / denom
            acc_total = acc_sup = acc_kd = 0.0
            print(
                f"Step {step:5d}/{cfg.train.max_steps} | total={t_avg:.4f} "
                f"(pinball={s_avg:.4f}, kd={k_avg:.4f}) | lr={lr:.2e} | elapsed={time.time()-t0:.1f}s"
            )
            history_log.append({"step": step, "total_loss": t_avg, "sup_loss": s_avg, "kd_loss": k_avg})

        if step % cfg.train.eval_every == 0 or step == cfg.train.max_steps:
            metrics, val_preds = evaluate_zero_shot(model, val_hist, val_future, val_periods, device)
            print(
                f"  >>> [Eval Step {step}] MASE(seasonal)={metrics['mase_seasonal']:.3f} | "
                f"WQL={metrics['wql']:.3f} | 80%Cov={metrics['cov80']*100:.1f}%"
            )
            plot_forecast_gallery(
                val_hist,
                val_future,
                val_preds,
                cfg.model.quantiles,
                fig_dir / f"forecast_step_{step:05d}.png",
                step=step,
                metrics=metrics,
            )
            save_distill_loss_curve(history_log, fig_dir / "loss_curve.png")

            if metrics["mase_seasonal"] < best_mase:
                best_mase = metrics["mase_seasonal"]
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, step, best_mase, asdict(cfg))
                print(f"  >>> [Best] 刷新最佳验证 MASE={best_mase:.4f}，已保存 best.pt")
            model.train()

        if step % cfg.train.save_every == 0 or step == cfg.train.max_steps:
            save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, step, best_mase, asdict(cfg))

    with open(out_dir / "distill_history.json", "w", encoding="utf-8") as f:
        json.dump(history_log, f, indent=2, ensure_ascii=False)
    print(f"[Done] 离线蒸馏完成！权重与曲线保存在: {out_dir}")


if __name__ == "__main__":
    main()
