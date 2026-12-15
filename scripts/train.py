"""Nano-TSFM 阶段一训练脚本（支持 Colab Pro BF16、梯度裁剪、断点续训与自动出图）。

用法示例：
  本地调试：
    python scripts/train.py --config configs/local_debug.yaml
  Colab Pro 15 分钟纯合成预训练（自动存盘到 Drive，断线重连后加 --resume auto 无缝续训）：
    python scripts/train.py --config configs/colab_synth_fast.yaml --output-dir /content/drive/MyDrive/nano_tsfm_runs/phase1 --resume auto
"""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from nano_tsfm.config import load_config
from nano_tsfm.data.real_corpus import MixedPretrainDataset
from nano_tsfm.data.synthetic import SyntheticSeriesDataset, build_synthetic_val_set
from nano_tsfm.eval_viz import evaluate_zero_shot, plot_forecast_gallery
from nano_tsfm.losses import pinball_loss
from nano_tsfm.model import NanoTSFM, causal_prefix_norm


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, max_steps: int, lr: float, min_lr: float, warmup_steps: int) -> float:
    """线性 Warmup + 余弦退火学习率调度。"""
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def save_loss_curve(history: list[dict], save_path: Path) -> None:
    if not history:
        return
    steps = [h["step"] for h in history]
    losses = [h["train_loss"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
    ax.plot(steps, losses, color="#2563EB", linewidth=1.8, label="Train Pinball Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Pinball Loss")
    ax.set_title("Nano-TSFM Training Loss Curve")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def save_checkpoint(
    path: Path,
    model: NanoTSFM,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_mase: float,
    cfg_dict: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 兼容 torch.compile 包装后的 _orig_mod
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "step": step,
            "best_mase": best_mase,
            "model_state": raw_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg_dict,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Nano-TSFM 纯从 0 预训练脚本")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖输出目录（Colab 可指向 Google Drive）")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖总训练步数")
    parser.add_argument("--real-cache-dir", type=str, default=None, help="真实语料缓存目录（设置后自动开启真实+合成混合预训练）")
    parser.add_argument("--real-ratio", type=float, default=None, help="混合预训练中真实语料占比（默认 0.70）")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="断点续训路径；填 'auto' 会自动尝试加载 output_dir/checkpoints/latest.pt",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.real_cache_dir is not None:
        cfg.data.real_cache_dir = args.real_cache_dir
    if args.real_ratio is not None:
        cfg.data.real_ratio = args.real_ratio

    p_in, p_out = cfg.model.p_in, cfg.model.p_out
    if (cfg.data.seq_len - p_out) <= 0 or (cfg.data.seq_len - p_out) % p_in != 0:
        raise ValueError(
            f"配置错误：seq_len ({cfg.data.seq_len}) - p_out ({p_out}) 必须为 p_in ({p_in}) 的正整数倍！"
        )

    set_seed(cfg.seed)
    out_dir = Path(cfg.train.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. 设备与混合精度配置（L4/A100 优先 BF16，T4 回退 FP16，CPU 用 FP32）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.train.use_amp and device.type == "cuda")
    if use_amp and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
        amp_label = "BF16"
    elif use_amp:
        amp_dtype = torch.float16
        use_scaler = True
        amp_label = "FP16"
    else:
        amp_dtype = torch.float32
        use_scaler = False
        amp_label = "FP32"

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Env] 设备: {gpu_name} | 精度模式: {amp_label} | 输出目录: {out_dir}")

    # 2. 构建模型与优化器
    model = NanoTSFM(cfg.model).to(device)
    n_params = model.count_parameters()
    print(f"[Model] NanoTSFM 参数量: {n_params / 1e6:.2f}M ({n_params:,})")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.train.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # 3. 断点续训检查
    start_step = 0
    best_mase = float("inf")
    resume_path = None
    if args.resume == "auto":
        candidate = ckpt_dir / "latest.pt"
        if candidate.exists():
            resume_path = candidate
    elif args.resume:
        resume_path = Path(args.resume)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        best_mase = float(ckpt.get("best_mase", float("inf")))
        print(f"[Resume] 成功从 {resume_path} 恢复训练（step={start_step}, best_mase={best_mase:.4f}）")

    if cfg.train.compile_model and device.type == "cuda":
        print("[Compile] 正在启用 torch.compile 加速（首次迭代编译约需 20~40 秒）...")
        model = torch.compile(model)

    # 4. 构建训练集（若指定 real_cache_dir 则开启真实+TSMixup+合成混合预训练，否则纯合成）
    if cfg.data.real_cache_dir:
        train_ds = MixedPretrainDataset(
            seq_len=cfg.data.seq_len,
            p_in=p_in,
            real_cache_dir=cfg.data.real_cache_dir,
            real_ratio=cfg.data.real_ratio,
            tsmixup_prob=cfg.data.tsmixup_prob,
            missing_rate_max=cfg.data.missing_rate_max,
            base_seed=cfg.seed + start_step,
        )
        data_mode = f"混合预训练 ({int(cfg.data.real_ratio*100)}%真实含TSMixup + {int((1-cfg.data.real_ratio)*100)}%合成)"
    else:
        train_ds = SyntheticSeriesDataset(
            seq_len=cfg.data.seq_len,
            p_in=p_in,
            missing_rate_max=cfg.data.missing_rate_max,
            base_seed=cfg.seed + start_step,
        )
        data_mode = "100% 纯合成数据"
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    train_iter = iter(train_loader)

    val_hist, val_future, val_periods = build_synthetic_val_set(
        n_samples=cfg.data.val_samples,
        context_len=cfg.data.val_context_len,
        horizon=cfg.data.val_horizon,
        p_in=p_in,
        seed=cfg.seed + 99999,
    )
    print(
        f"[Data] 模式={data_mode} | 训练长度={cfg.data.seq_len} (单条含 {(cfg.data.seq_len - p_out) // p_in} 块积木) | "
        f"在线验证集={cfg.data.val_samples} 条 (历史 {cfg.data.val_context_len} -> 预测 {cfg.data.val_horizon})"
    )

    # 5. 训练主循环
    history_log: list[dict] = []
    running_loss = 0.0
    t0 = time.time()
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    model.train()
    for step in range(start_step + 1, cfg.train.max_steps + 1):
        lr = get_lr(step - 1, cfg.train.max_steps, cfg.train.lr, cfg.train.min_lr, cfg.train.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = next(train_iter).to(device, non_blocking=True)  # [B, seq_len]

        # 因果归一化：用前 norm_patches 块定尺子，并严格屏蔽前缀未满位置的 Loss（零未来泄漏）
        n_patches = (cfg.data.seq_len - p_out) // p_in
        norm_patches = min(cfg.model.norm_patches, n_patches)
        y_norm, valid, _, _ = causal_prefix_norm(batch, norm_patches * p_in)
        x_in, v_in = y_norm[:, :-p_out], valid[:, :-p_out]
        targets = y_norm[:, p_in:].unfold(1, size=p_out, step=p_in)      # [B, N, p_out]
        t_valid = valid[:, p_in:].unfold(1, size=p_out, step=p_in).clone()  # [B, N, p_out]
        if norm_patches > 1:
            t_valid[:, : norm_patches - 1, :] = 0.0

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            preds = model(x_in, v_in)                                    # [B, N, p_out, K]
            loss = pinball_loss(preds, targets, t_valid, cfg.model.quantiles)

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

        running_loss += float(loss.item())

        if step % cfg.train.log_every == 0 or step == 1:
            denom = 1 if step == 1 else cfg.train.log_every
            avg_loss = running_loss / denom
            running_loss = 0.0
            elapsed = time.time() - t0
            print(f"Step {step:5d}/{cfg.train.max_steps} | loss={avg_loss:.4f} | lr={lr:.2e} | elapsed={elapsed:.1f}s")
            history_log.append({"step": step, "train_loss": avg_loss, "lr": lr})

        if step % cfg.train.eval_every == 0 or step == cfg.train.max_steps:
            metrics, val_preds = evaluate_zero_shot(raw_model, val_hist, val_future, val_periods, device)
            print(
                f"  >>> [Eval Step {step}] "
                f"MASE(seasonal)={metrics['mase_seasonal']:.3f} | "
                f"MASE(naive1)={metrics['mase_naive1']:.3f} | "
                f"WQL={metrics['wql']:.3f} | "
                f"80%区间覆盖率={metrics['cov80'] * 100:.1f}%"
            )
            fig_path = fig_dir / f"forecast_step_{step:05d}.png"
            plot_forecast_gallery(
                val_hist, val_future, val_preds, cfg.model.quantiles, fig_path, step=step, metrics=metrics
            )
            save_loss_curve(history_log, fig_dir / "loss_curve.png")

            if metrics["mase_seasonal"] < best_mase:
                best_mase = metrics["mase_seasonal"]
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, step, best_mase, asdict(cfg))
                print(f"  >>> [Best] 刷新最佳 MASE={best_mase:.4f}，已保存到 {ckpt_dir / 'best.pt'}")
            model.train()

        if step % cfg.train.save_every == 0 or step == cfg.train.max_steps:
            save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, step, best_mase, asdict(cfg))

    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history_log, f, indent=2, ensure_ascii=False)
    print(f"[Done] 训练完成！最佳 Zero-shot MASE(seasonal)={best_mase:.4f}，图片与权重保存在: {out_dir}")


if __name__ == "__main__":
    main()
