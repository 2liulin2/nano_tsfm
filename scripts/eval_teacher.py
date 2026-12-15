"""评测大厂开源老师（Chronos-Bolt-Base 205M）在同一套 4 个真实 Zero-Shot 集上的上限分数。

用法示例：
  python scripts/eval_teacher.py \
      --model-id amazon/chronos-bolt-base \
      --output-dir /content/drive/MyDrive/nano_tsfm_outputs/benchmarks/teacher_chronos_bolt_base
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from nano_tsfm.data.real_corpus import ZERO_SHOT_BENCHMARK_SPECS
from nano_tsfm.eval_viz import plot_forecast_gallery
from nano_tsfm.losses import compute_mase, compute_wql
from nano_tsfm.teacher import ChronosBoltTeacher

# 复用阶段二评测脚本的窗口切分与 Seasonal Naive 基线，确保 100% 公平同台！
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_benchmark import build_seasonal_naive_forecast, load_benchmark_windows


QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MEDIAN_IDX = 4


def main() -> None:
    parser = argparse.ArgumentParser(description="评测大厂老师在 4 个真实 Zero-Shot 数据集上的参考上限")
    parser.add_argument("--model-id", type=str, default="amazon/chronos-bolt-base")
    parser.add_argument("--tag", type=str, default="teacher_chronos_bolt_base")
    parser.add_argument("--output-dir", type=str, default="outputs/benchmarks/teacher_chronos_bolt_base")
    parser.add_argument("--context-len", type=int, default=512)
    parser.add_argument("--max-series", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--datasets", type=str, nargs="+", default=list(ZERO_SHOT_BENCHMARK_SPECS.keys()))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Teacher] 正在加载大厂老师模型: {args.model_id} ...")
    teacher = ChronosBoltTeacher(model_id=args.model_id)
    print(f"[Teacher] 加载完成 | device={teacher.device} | dtype={teacher.dtype}")

    rows: List[Dict] = []
    for ds_name in args.datasets:
        spec = ZERO_SHOT_BENCHMARK_SPECS.get(ds_name, {"seasonality": 24, "horizon": 48, "domain": "Custom"})
        print(f"\n[Eval Teacher] 数据集: {ds_name} ({spec['domain']}, H={spec['horizon']}, S={spec['seasonality']}) ...")
        hist, fut = load_benchmark_windows(
            ds_name, context_len=args.context_len, horizon=spec["horizon"], max_series=args.max_series
        )

        preds_list = []
        t0 = time.perf_counter()
        for start in range(0, hist.shape[0], args.batch_size):
            batch_h = hist[start : start + args.batch_size]
            batch_p = teacher.predict_quantiles(batch_h, horizon=spec["horizon"], quantiles=QUANTILES)
            preds_list.append(batch_p)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        preds = torch.cat(preds_list, dim=0)
        median = preds[..., MEDIAN_IDX]

        mase_model = compute_mase(median, fut, hist, seasonality=spec["seasonality"])
        wql_model = compute_wql(preds, fut, QUANTILES)
        cov80 = float(((fut >= preds[..., 0]) & (fut <= preds[..., -1])).float().mean().item())

        sn_point = build_seasonal_naive_forecast(hist, spec["horizon"], spec["seasonality"])
        mase_sn = compute_mase(sn_point, fut, hist, seasonality=spec["seasonality"])
        wql_sn = compute_wql(sn_point.unsqueeze(-1).repeat(1, 1, len(QUANTILES)), fut, QUANTILES)

        metrics = {
            "tag": args.tag,
            "dataset": ds_name,
            "domain": spec["domain"],
            "n_series": int(hist.shape[0]),
            "horizon": int(spec["horizon"]),
            "seasonality": int(spec["seasonality"]),
            "mase_seasonal": mase_model,
            "naive_mase": mase_sn,
            "wql": wql_model,
            "naive_wql": wql_sn,
            "cov80": cov80,
            "ms_per_series": elapsed_ms / max(1, hist.shape[0]),
        }
        rows.append(metrics)
        print(
            f"  -> {args.tag}: MASE={mase_model:.3f} | WQL={wql_model:.3f} | "
            f"80%Cov={cov80*100:.1f}% | {metrics['ms_per_series']:.2f} ms/series"
        )
        plot_forecast_gallery(
            hist,
            fut,
            preds,
            QUANTILES,
            fig_dir / f"benchmark_{ds_name}.png",
            step=0,
            metrics=metrics,
            show_hist_len=min(168, hist.shape[1]),
        )

    gmean_mase = float(np.exp(np.mean(np.log([max(r["mase_seasonal"], 1e-6) for r in rows]))))
    gmean_wql = float(np.exp(np.mean(np.log([max(r["wql"], 1e-6) for r in rows]))))
    gmean_sn_mase = float(np.exp(np.mean(np.log([max(r["naive_mase"], 1e-6) for r in rows]))))
    gmean_sn_wql = float(np.exp(np.mean(np.log([max(r["naive_wql"], 1e-6) for r in rows]))))
    mean_cov = float(np.mean([r["cov80"] for r in rows]))

    print("\n" + "=" * 78)
    print(f"大厂老师参考上限总成绩单 [{args.tag}]")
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
        "model_id": args.model_id,
        "params_m": 205.0,
        "gmean_mase": gmean_mase,
        "gmean_wql": gmean_wql,
        "gmean_naive_mase": gmean_sn_mase,
        "gmean_naive_wql": gmean_sn_wql,
        "mean_cov80": mean_cov,
        "per_dataset": rows,
    }
    with open(out_dir / f"results_{args.tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fieldnames = [
        "tag", "dataset", "domain", "n_series", "horizon", "seasonality",
        "mase_seasonal", "naive_mase", "wql", "naive_wql", "cov80", "ms_per_series",
    ]
    with open(out_dir / f"results_{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"[Saved] 大厂老师评测结果已保存至: {out_dir}")


if __name__ == "__main__":
    main()
