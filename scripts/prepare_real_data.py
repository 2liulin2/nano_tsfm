"""一键下载并缓存阶段二真实多领域预训练语料到本地盘（Colab 推荐缓存到 /content/）。

用法示例：
  python scripts/prepare_real_data.py --cache-dir /content/nano_tsfm_cache/train_corpus
"""

import argparse

from nano_tsfm.data.real_corpus import DEFAULT_TRAIN_SUBSETS, download_and_cache_train_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并缓存阶段二多领域真实预训练语料")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data/real_train_cache",
        help="本地二进制缓存输出目录（Colab 强烈建议放 /content/ 下提速 50 倍）",
    )
    parser.add_argument(
        "--subsets",
        type=str,
        nargs="+",
        default=list(DEFAULT_TRAIN_SUBSETS),
        help="要拉取的 autogluon/chronos_datasets 子集名称",
    )
    parser.add_argument("--min-len", type=int, default=128, help="最短保留序列长度")
    parser.add_argument("--max-series-per-subset", type=int, default=4000, help="每个子集最多保留条数")
    args = parser.parse_args()

    download_and_cache_train_corpus(
        cache_dir=args.cache_dir,
        subsets=args.subsets,
        min_len=args.min_len,
        max_series_per_subset=args.max_series_per_subset,
    )


if __name__ == "__main__":
    main()
