"""零硬盘占用的“积木拼盘”合成时序生成器（阶段一核心数据源）。

每条序列由随机组合的积木拼成：
  趋势（线性/折线/曲线）+ 多重周期谐波（含不对称波峰）+ AR(1)相关噪声
  + 偶发尖峰/台阶跳变/夜间归零 + 随机量纲缩放 + 随机缺失值 NaN。
"""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


COMMON_PERIODS = (7.0, 12.0, 24.0, 48.0, 96.0, 168.0)


def _sample_trend(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """随机生成平直、线性、带拐点折线或平缓曲线趋势。"""
    u = t / max(len(t) - 1, 1)  # 归一化到 [0, 1]
    kind = rng.choice(["flat", "linear", "piecewise", "quad"], p=[0.25, 0.35, 0.25, 0.15])
    if kind == "flat":
        return np.zeros_like(u)
    if kind == "linear":
        slope = rng.uniform(-2.5, 2.5)
        return slope * u
    if kind == "piecewise":
        cp = rng.uniform(0.25, 0.75)
        s1 = rng.uniform(-2.0, 2.0)
        s2 = rng.uniform(-2.0, 2.0)
        return np.where(u < cp, s1 * u, s1 * cp + s2 * (u - cp))
    # quad
    a = rng.uniform(-1.5, 1.5)
    b = rng.uniform(-1.5, 1.5)
    return a * (u ** 2) + b * u


def _sample_seasonality(t: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    """随机叠加 1~3 个周期波，每个周期含 1~3 次谐波（模拟真实非正弦尖峰）。"""
    n_waves = int(rng.integers(1, 4))
    seasonal = np.zeros_like(t, dtype=np.float64)
    dominant_period = 1
    max_amp = -1.0

    for _ in range(n_waves):
        if rng.random() < 0.65:
            # 偏向真实常见周期（日/周/半日等）
            period = float(rng.choice(COMMON_PERIODS))
        else:
            # 连续对数均匀采样，防止模型死记固定周期
            period = float(np.exp(rng.uniform(np.log(6.0), np.log(120.0))))

        amp = float(rng.uniform(0.4, 2.0))
        if amp > max_amp:
            max_amp = amp
            dominant_period = max(1, int(round(period)))

        # 叠加 1~3 次谐波，生成更接近真实负荷/销量的尖峰和平谷波形
        n_harmonics = int(rng.integers(1, 4))
        wave = np.zeros_like(t, dtype=np.float64)
        for k in range(1, n_harmonics + 1):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            h_amp = amp / (k ** rng.uniform(1.0, 1.8))
            wave += h_amp * np.sin(2.0 * np.pi * k * t / period + phase)

        # 25% 概率加一个缓慢振幅包络（例如淡旺季波动幅度变化）
        if rng.random() < 0.25:
            env_period = rng.uniform(len(t) * 0.8, len(t) * 3.0)
            envelope = 1.0 + rng.uniform(0.15, 0.45) * np.sin(2.0 * np.pi * t / env_period + rng.uniform(0, 6.28))
            wave *= envelope

        seasonal += wave

    return seasonal, dominant_period


def _sample_ar1_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    """生成带局部自相关的 AR(1) 噪声 + 白噪声。"""
    phi = float(rng.uniform(0.0, 0.8)) if rng.random() < 0.7 else 0.0
    sigma = float(rng.uniform(0.05, 0.45))
    eps = rng.normal(0.0, sigma, size=length)
    if phi == 0.0:
        return eps
    noise = np.empty(length, dtype=np.float64)
    noise[0] = eps[0]
    scale = np.sqrt(1.0 - phi * phi)
    for i in range(1, length):
        noise[i] = phi * noise[i - 1] + scale * eps[i]
    return noise


def generate_one_series(
    length: int,
    rng: np.random.Generator,
    missing_rate_max: float = 0.10,
    protect_prefix: int = 16,
    allow_missing: bool = True,
) -> Tuple[np.ndarray, int]:
    """生成单条多样性合成时间序列，并返回主导周期（供验证集算 Seasonal Naive）。"""
    t = np.arange(length, dtype=np.float64)
    trend = _sample_trend(t, rng)
    seasonal, dominant_period = _sample_seasonality(t, rng)
    noise = _sample_ar1_noise(length, rng)

    y = trend + seasonal + noise

    # 15% 概率加入偶发异常尖峰
    if rng.random() < 0.15:
        n_spikes = int(rng.integers(1, 4))
        idx = rng.integers(protect_prefix, length, size=n_spikes)
        y[idx] += rng.choice([-1.0, 1.0], size=n_spikes) * rng.uniform(1.5, 4.0, size=n_spikes)

    # 10% 概率模拟非负/夜间归零（类似光伏出力或零售淡季）
    if rng.random() < 0.10:
        y = np.maximum(y - np.percentile(y, rng.uniform(10, 40)), 0.0)

    # 随机全局量纲（跨越 0.01 到 10000）+ 随机偏置，锤炼因果归一化不变性
    global_scale = 10.0 ** float(rng.uniform(-2.0, 4.0))
    global_offset = float(rng.uniform(-5.0, 5.0)) * global_scale
    y = (y * global_scale + global_offset).astype(np.float32)

    # 随机挖空缺失值（40% 样本含缺失，保证首个输入 Patch 至少留一半有效点）
    if allow_missing and missing_rate_max > 0 and rng.random() < 0.40:
        rate = float(rng.uniform(0.01, missing_rate_max))
        mask = rng.random(length) < rate
        # 随机加一小段连续断网缺失块
        if rng.random() < 0.5 and length > protect_prefix + 12:
            blk_len = int(rng.integers(2, max(3, int(length * 0.04))))
            start = int(rng.integers(protect_prefix, length - blk_len))
            mask[start : start + blk_len] = True
        # 保护开头第一块不全为空
        if mask[:protect_prefix].sum() > protect_prefix // 2:
            mask[:protect_prefix] = False
        y[mask] = np.nan

    return y, dominant_period


class SyntheticSeriesDataset(IterableDataset):
    """无限流式合成数据集：现算现喂、零硬盘占用、多进程 Worker 自动隔离随机种子。"""

    def __init__(
        self,
        seq_len: int,
        p_in: int,
        missing_rate_max: float = 0.10,
        base_seed: int = 42,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.p_in = p_in
        self.missing_rate_max = missing_rate_max
        self.base_seed = base_seed

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        # 不同进程/不同轮次使用独立随机数流，避免重复样本
        rng = np.random.default_rng(self.base_seed + worker_id * 100003)
        while True:
            y, _ = generate_one_series(
                length=self.seq_len,
                rng=rng,
                missing_rate_max=self.missing_rate_max,
                protect_prefix=self.p_in,
                allow_missing=True,
            )
            yield torch.from_numpy(y)


def build_synthetic_val_set(
    n_samples: int,
    context_len: int,
    horizon: int,
    p_in: int,
    seed: int = 123456,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """生成固定不变的 Zero-shot 验证集（独立随机种子，未来答案不含缺失值）。"""
    rng = np.random.default_rng(seed)
    total_len = context_len + horizon
    histories = np.empty((n_samples, context_len), dtype=np.float32)
    futures = np.empty((n_samples, horizon), dtype=np.float32)
    periods = np.empty(n_samples, dtype=np.int64)

    for i in range(n_samples):
        series, dom_period = generate_one_series(
            length=total_len,
            rng=rng,
            missing_rate_max=0.05,
            protect_prefix=p_in,
            allow_missing=True,
        )
        # 未来真值不挖空，保证验证指标干净可复现
        hist = series[:context_len].copy()
        fut = series[context_len:].copy()
        if np.isnan(fut).any():
            # 简单重新生成无缺失的完整序列再仅对历史挖空
            clean, dom_period = generate_one_series(
                length=total_len, rng=rng, missing_rate_max=0.0, protect_prefix=p_in, allow_missing=False
            )
            hist, fut = clean[:context_len], clean[context_len:]
        histories[i] = hist
        futures[i] = fut
        periods[i] = dom_period

    return torch.from_numpy(histories), torch.from_numpy(futures), periods
