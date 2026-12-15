"""真实世界 Zero-shot 基准评测脚本（4 个严格未见跨领域公开数据集）。

支持评测任意已保存的 NanoTSFM 权重（如阶段一纯合成 5M 模型 vs 阶段二真实+合成 25M 模型），
与“照抄上一周期（Seasonal Naive）”基线同台对比 MASE / WQL / 80% 区间覆盖率，并生成预测对比图。

用法示例：
  python scripts/eval_benchmark.py \
      --checkpoint /content/drive/MyDrive/nano_tsfm_outputs/phase1_synth_fast/checkpoints/best.pt \
      --output-dir /content/drive/MyDrive/nano_tsfm_outputs/benchmarks/phase1_synth_5m \
      --tag phase1_synth_5m
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from nano_tsfm.config import ModelConfig
from nano_tsfm.data.real_corpus import (
    ZERO_SHOT_BENCHMARK_SPECS,
    extract_numeric_series_from_hf_dataset,
)
from nano_tsfm.eval_viz import plot_forecast_gallery
from nano_tsfm.losses import compute_mase, compute_wql
from nano_tsfm.model import NanoTSFM


def load_model_from_checkpoint(ckpt_path: str | Path, device: torch.device) -> Tuple[NanoTSFM, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_model_cfg = dict(ckpt["config"]["model"])
    if "quantiles" in raw_model_cfg:
        raw_model_cfg["quantiles"] = tuple(float(q) for q in raw_model_cfg["quantiles"])
    model_cfg = ModelConfig(**raw_model_cfg)
    model = NanoTSFM(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def build_seasonal_naive_forecast(history: torch.Tensor, horizon: int, seasonality: int) -> torch.Tensor:
    """构造“照抄上一周期（Seasonal Naive）”点预测基线 [B, H]。"""
    B, L = history.shape
    s = max(1, min(seasonality, L))
    last_season = torch.nan_to_num(history[:, -s:], nan=0.0)
    reps = (horizon + s - 1) // s
    return last_season.repeat(1, reps)[:, :horizon]


def load_benchmark_windows(
    dataset_name: str,
    context_len: int,
    horizon: int,
    max_series: int = 128,
    repo_id: str = "autogluon/chronos_datasets",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """从 Hugging Face 加载单个 Zero-shot 考试集，取每条序列末尾 horizon 步作为真值。"""
    from datasets import load_dataset

    ds = load_dataset(repo_id, dataset_name, split="train")
    min_total = max(horizon * 3, 96)
    seqs = extract_numeric_series_from_hf_dataset(ds, min_len=min_total, max_series=max_series * 2)

    hists: List[np.ndarray] = []
    futs: List[np.ndarray] = []
    for arr in seqs:
        if len(arr) < horizon + 32:
            continue
        fut = arr[-horizon:]
        if not np.isfinite(fut).all():
            continue
        hist_raw = arr[:-horizon]
        if len(hist_raw) >= context_len:
            hist = hist_raw[-context_len:]
        else:
            hist = np.full(context_len, np.nan, dtype=np.float32)
            hist[-len(hist_raw) :] = hist_raw
        # 确保历史窗口有效观测充足
        if np.isfinite(hist).sum() < 32:
            continue
        hists.append(hist)
        futs.append(fut)
        if len(hists) >= max_series:
            break

    if not hists:
        raise RuntimeError(f"数据集 {dataset_name} 未能提取出有效测试窗口")
    return torch.from_numpy(np.stack(hists, axis=0)), torch.from_numpy(np.stack(futs, axis=0))


def evaluate_on_windows(
    model: NanoTSFM,
    hist: torch.Tensor,
    fut: torch.Tensor,
    seasonality: int,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[Dict[str, float], torch.Tensor]:
    """在单数据集测试窗口上同时评测 NanoTSFM 与 Seasonal Naive 基线。"""
    horizon = fut.shape[1]
    preds_list = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, hist.shape[0], batch_size):
            batch_h = hist[start : start + batch_size].to(device)
            batch_p = model.forecast(batch_h, horizon=horizon).cpu()
            preds_list.append(batch_p)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preds = torch.cat(preds_list, dim=0)  # [N, H, K]
    median = preds[..., model.median_idx]

    mase_model = compute_mase(median, fut, hist, seasonality=seasonality)
    wql_model = compute_wql(preds, fut, model.quantiles)
    cov80 = float(((fut >= preds[..., 0]) & (fut <= preds[..., -1])).float().mean().item())

    # 计算 Seasonal Naive 自身在测试集上的 MASE 和 WQL 作为对照标尺
    sn_point = build_seasonal_naive_forecast(hist, horizon, seasonality)
    mase_sn = compute_mase(sn_point, fut, hist, seasonality=seasonality)
    sn_quantiles = sn_point.unsqueeze(-1).repeat(1, 1, len(model.quantiles))
    wql_sn = compute_wql(sn_quantiles, fut, model.quantiles)

    metrics = {
        "n_series": int(hist.shape[0]),
        "horizon": int(horizon),
        "seasonality": int(seasonality),
        "mase_seasonal": mase_model,
        "wql": wql_model,
        "cov80": cov80,
        "naive_mase": mase_sn,
        "naive_wql": wql_sn,
        "ms_per_series": elapsed_ms / max(1, hist.shape[0]),
    }
    return metrics, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Nano-TSFM 真实世界 Zero-shot 基准评测")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型权重路径（best.pt）")
    parser.add_argument("--output-dir", type=str, default="outputs/benchmark", help="评测报告与图片输出目录")
    parser.add_argument("--tag", type=str, default="nano_tsfm", help="模型标签（如 phase1_synth_5m）")
    parser.add_argument("--context-len", type=int, default=512, help="测试时给模型看的历史长度")
    parser.add_argument("--max-series", type=int, default=128, help="每个数据集最多抽测条数")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=list(ZERO_SHOT_BENCHMARK_SPECS.keys()),
        help="要评测的考试集名称列表",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    step = int(ckpt.get("step", 0))
    print(
        f"[Benchmark] 模型={args.tag} | 参数量={model.count_parameters()/1e6:.2f}M | "
        f"ckpt_step={step} | device={device}"
    )

    rows: List[Dict] = []
    for ds_name in args.datasets:
        spec = ZERO_SHOT_BENCHMARK_SPECS.get(ds_name, {"seasonality": 24, "horizon": 48, "domain": "Custom"})
        print(f"\n[Eval] 正在评测真实数据集: {ds_name} ({spec['domain']}, H={spec['horizon']}, S={spec['seasonality']}) ...")
        try:
            hist, fut = load_benchmark_windows(
                ds_name, context_len=args.context_len, horizon=spec["horizon"], max_series=args.max_series
            )
            metrics, preds = evaluate_on_windows(model, hist, fut, spec["seasonality"], device)
            metrics["dataset"] = ds_name
            metrics["domain"] = spec["domain"]
            metrics["tag"] = args.tag
            rows.append(metrics)

            print(
                f"  -> Nano-TSFM: MASE={metrics['mase_seasonal']:.3f} | WQL={metrics['wql']:.3f} | "
                f"80%Cov={metrics['cov80']*100:.1f}% | {metrics['ms_per_series']:.2f} ms/series"
            )
            print(
                f"  -> Seasonal Naive 基线: MASE={metrics['naive_mase']:.3f} | WQL={metrics['naive_wql']:.3f}"
            )
            plot_forecast_gallery(
                hist,
                fut,
                preds,
                model.quantiles,
                fig_dir / f"benchmark_{ds_name}.png",
                step=step,
                metrics=metrics,
                show_hist_len=min(168, hist.shape[1]),
            )
        except Exception as e:
            print(f"  [Error] 评测 {ds_name} 失败：{e}")

    if not rows:
        raise RuntimeError("所有基准数据集均评测失败！")

    # 计算 Chronos / GIFT-Eval 标准汇总：几何平均（跨领域防极端值主导）
    gmean_mase = float(np.exp(np.mean(np.log([max(r["mase_seasonal"], 1e-6) for r in rows]))))
    gmean_wql = float(np.exp(np.mean(np.log([max(r["wql"], 1e-6) for r in rows]))))
    gmean_sn_mase = float(np.exp(np.mean(np.log([max(r["naive_mase"], 1e-6) for r in rows]))))
    gmean_sn_wql = float(np.exp(np.mean(np.log([max(r["naive_wql"], 1e-6) for r in rows]))))
    mean_cov = float(np.mean([r["cov80"] for r in rows]))

    print("\n" + "=" * 78)
    print(f"真实世界 Zero-Shot 总成绩单 [{args.tag}]")
    print("-" * 78)
    print(f"{'Dataset':<32} {'MASE':>8} {'SN_MASE':>8} {'WQL':>8} {'SN_WQL':>8} {'Cov80':>8}")
    for r in rows:
        print(
            f"{r['dataset']:<32} {r['mase_seasonal']:>8.3f} {r['naive_mase']:>8.3f} "
            f"{r['wql']:>8.3f} {r['naive_wql']:>8.3f} {r['cov80']*100:>7.1f}%"
        )
    print("-" * 78)
    print(
        f"{'GeoMean (Overall)':<32} {gmean_mase:>8.3f} {gmean_sn_mase:>8.3f} "
        f"{gmean_wql:>8.3f} {gmean_sn_wql:>8.3f} {mean_cov*100:>7.1f}%"
    )
    print("=" * 78)

    summary = {
        "tag": args.tag,
        "checkpoint": str(args.checkpoint),
        "params_m": round(model.count_parameters() / 1e6, 3),
        "gmean_mase": gmean_mase,
        "gmean_wql": gmean_wql,
        "gmean_naive_mase": gmean_sn_mase,
        "gmean_naive_wql": gmean_sn_wql,
        "mean_cov80": mean_cov,
        "per_dataset": rows,
    }
    with open(out_dir / f"results_{args.tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    csv_path = out_dir / f"results_{args.tag}.csv"
    fieldnames = ["tag", "dataset", "domain", "n_series", "horizon", "seasonality", "mase_seasonal", "naive_mase", "wql", "naive_wql", "cov80", "ms_per_series"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"[Saved] 报告与预测图已保存至: {out_dir}")


if __name__ == "__main__":
    main()
