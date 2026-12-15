"""离线缓存蒸馏造题脚本：请大厂老师一次性批改 20,000 道题并存盘，彻底释放显存！

设计亮点：
  每道题统一保存为 (history [512], future [64], teacher_q [64, 9])，
  512 同时整除 p_in=16 (5.3M 学生) 和 p_in=32 (27.5M 学生)，
  因此一次造题（T4 约 2 分钟 / L4 约 30 秒，仅占 ~90MB 硬盘），两个学生都能直接共用！

用法示例：
  python scripts/generate_distill_cache.py \
      --real-cache-dir /content/nano_tsfm_cache/train_corpus \
      --out-dir /content/nano_tsfm_cache/distill_cache \
      --num-samples 20000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from nano_tsfm.data.real_corpus import RealCorpusPool
from nano_tsfm.data.synthetic import generate_one_series
from nano_tsfm.teacher import ChronosBoltTeacher


QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def sample_distill_windows(
    num_samples: int,
    context_len: int,
    horizon: int,
    real_cache_dir: str | None,
    real_ratio: float,
    tsmixup_prob: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """抽取干净的 (history [N, C], future [N, H]) 样本，保证开头和未来段均有有效值。"""
    rng = np.random.default_rng(seed)
    pool = RealCorpusPool(real_cache_dir) if real_cache_dir else None
    total_len = context_len + horizon

    histories = np.empty((num_samples, context_len), dtype=np.float32)
    futures = np.empty((num_samples, horizon), dtype=np.float32)

    i = 0
    attempts = 0
    max_attempts = num_samples * 10
    while i < num_samples and attempts < max_attempts:
        attempts += 1
        if pool is not None and rng.random() < real_ratio:
            if rng.random() < tsmixup_prob:
                seq = pool.sample_tsmixup(total_len, p_in=32, rng=rng)
            else:
                seq = pool.sample_crop(total_len, p_in=32, rng=rng)
        else:
            seq, _ = generate_one_series(
                length=total_len,
                rng=rng,
                missing_rate_max=0.05,
                protect_prefix=32,
                allow_missing=True,
            )

        hist = seq[:context_len]
        fut = seq[context_len:]
        # 确保历史段有足够有效观测（>= 64 个点），且未来段至少一半有效
        if np.isfinite(hist).sum() < 64 or np.isfinite(fut).sum() < horizon // 2:
            continue
        # 避免极度退化的全常数历史
        if np.nanstd(hist) < 1e-6:
            continue

        histories[i] = hist
        futures[i] = fut
        i += 1

    if i < num_samples:
        histories = histories[:i]
        futures = futures[:i]
    return histories, futures


def main() -> None:
    parser = argparse.ArgumentParser(description="生成大厂老师离线软标签缓存（供 5.3M & 27.5M 学生共用）")
    parser.add_argument("--model-id", type=str, default="amazon/chronos-bolt-base")
    parser.add_argument("--real-cache-dir", type=str, default=None, help="阶段二真实语料缓存目录")
    parser.add_argument("--out-dir", type=str, default="data/distill_cache", help="离线蒸馏缓存输出目录")
    parser.add_argument("--num-samples", type=int, default=20000, help="造题总条数（默认 20000）")
    parser.add_argument("--context-len", type=int, default=512, help="历史长度（需同时整除 16 和 32）")
    parser.add_argument("--horizon", type=int, default=64, help="老师预测步长（Chronos-Bolt 原生直出 64）")
    parser.add_argument("--real-ratio", type=float, default=0.70, help="真实多领域样本占比")
    parser.add_argument("--tsmixup-prob", type=float, default=0.25, help="真实样本中 TSMixup 占比")
    parser.add_argument("--batch-size", type=int, default=128, help="老师推理批次大小")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Sample] 正在抽取 {args.num_samples} 条混合训练窗口 (C={args.context_len}, H={args.horizon}) ...")
    t0 = time.time()
    histories, futures = sample_distill_windows(
        num_samples=args.num_samples,
        context_len=args.context_len,
        horizon=args.horizon,
        real_cache_dir=args.real_cache_dir,
        real_ratio=args.real_ratio,
        tsmixup_prob=args.tsmixup_prob,
        seed=args.seed,
    )
    n = len(histories)
    print(f"[Sample] 完成抽取 {n} 条有效窗口（耗时 {time.time() - t0:.1f}s）")

    print(f"[Teacher] 正在加载 {args.model_id} 批量生成 9 分位数软标签 ...")
    teacher = ChronosBoltTeacher(model_id=args.model_id)
    teacher_q = np.empty((n, args.horizon, len(QUANTILES)), dtype=np.float32)

    t1 = time.time()
    for start in tqdm(range(0, n, args.batch_size), desc="Teacher Labeling"):
        end = min(n, start + args.batch_size)
        batch_h = torch.from_numpy(histories[start:end])
        q_pred = teacher.predict_quantiles(batch_h, horizon=args.horizon, quantiles=QUANTILES)
        teacher_q[start:end] = q_pred.numpy()

    # 过滤掉老师偶尔输出非有限值的极端样本
    good = np.isfinite(teacher_q).all(axis=(1, 2))
    if not good.all():
        dropped = int((~good).sum())
        print(f"[Filter] 已过滤 {dropped} 条含非有限软标签的极端样本")
        histories, futures, teacher_q = histories[good], futures[good], teacher_q[good]

    np.save(out_dir / "histories.npy", histories)
    np.save(out_dir / "futures.npy", futures)
    np.save(out_dir / "teacher_quantiles.npy", teacher_q)

    meta = {
        "teacher_model_id": args.model_id,
        "num_samples": int(len(histories)),
        "context_len": int(args.context_len),
        "horizon": int(args.horizon),
        "quantiles": list(QUANTILES),
        "real_ratio": args.real_ratio,
        "tsmixup_prob": args.tsmixup_prob,
        "elapsed_sec": round(time.time() - t1, 1),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    size_mb = sum(p.stat().st_size for p in out_dir.glob("*.npy")) / (1024 * 1024)
    print(
        f"[Done] 离线蒸馏题库已保存到 {out_dir}（{len(histories)} 条，占硬盘 {size_mb:.1f} MB，老师推理耗时 {meta['elapsed_sec']}s）！"
    )


if __name__ == "__main__":
    main()
