"""Nano-TSFM 核心单元测试：验证 5 大数学性质与端到端可运行性。"""

import numpy as np
import pytest
import torch

from nano_tsfm.config import ModelConfig
from nano_tsfm.data.real_corpus import (
    MixedPretrainDataset,
    RealCorpusPool,
    download_and_cache_train_corpus,
    save_corpus_cache,
)
from nano_tsfm.data.synthetic import build_synthetic_val_set, generate_one_series
from nano_tsfm.losses import compute_mase, compute_wql, distillation_loss, pinball_loss
from nano_tsfm.model import NanoTSFM, causal_prefix_norm


def _tiny_model() -> NanoTSFM:
    cfg = ModelConfig(
        p_in=8,
        p_out=16,
        d_model=32,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        quantiles=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    )
    return NanoTSFM(cfg)


def test_causal_prefix_norm_no_future_leakage_and_scale_invariance():
    """验证推导一：绝不偷看未来 + 任意缩放平移不变性。"""
    torch.manual_seed(0)
    p_in = 8
    y_a = torch.randn(4, 32) * 5.0 + 20.0
    y_b = y_a.clone()
    y_b[:, p_in:] = 999999.0  # 极端篡改未来段

    norm_a, _, mu_a, sig_a = causal_prefix_norm(y_a, p_in)
    norm_b, _, mu_b, sig_b = causal_prefix_norm(y_b, p_in)

    assert torch.allclose(mu_a, mu_b)
    assert torch.allclose(sig_a, sig_b)
    assert torch.allclose(norm_a[:, :p_in], norm_b[:, :p_in])

    # 尺度不变性：整体放大 500 倍再加 12345，归一化后必须几乎完全一致
    y_scaled = y_a * 500.0 + 12345.0
    norm_scaled, _, _, _ = causal_prefix_norm(y_scaled, p_in)
    assert torch.allclose(norm_a, norm_scaled, atol=1e-4)


def test_model_strict_causality():
    """验证推导二：篡改最后一块积木，绝不能影响前面任何一块积木的输出。"""
    torch.manual_seed(1)
    model = _tiny_model().eval()
    x1 = torch.randn(2, 32)
    valid = torch.ones_like(x1)

    x2 = x1.clone()
    x2[:, -8:] += 100.0  # 只修改第 4 块积木

    with torch.no_grad():
        out1 = model(x1, valid)  # [2, 4, 16, 9]
        out2 = model(x2, valid)

    # 前 3 块积木的预测必须分毫不差
    assert torch.allclose(out1[:, :-1], out2[:, :-1], atol=1e-5)
    # 最后 1 块积木确实发生了变化
    assert not torch.allclose(out1[:, -1], out2[:, -1], atol=1e-3)


def test_quantile_strict_monotonicity():
    """验证推导四：9 条分位数预测线严格递增，绝对杜绝交叉。"""
    torch.manual_seed(2)
    model = _tiny_model().eval()
    x = torch.randn(3, 24)
    valid = torch.ones_like(x)
    with torch.no_grad():
        preds = model(x, valid)  # [3, 3, 16, 9]
    diffs = preds[..., 1:] - preds[..., :-1]
    assert (diffs > 0).all()


def test_nan_resilience_and_distillation_loss():
    """验证缺失值 NaN 抗造能力以及阶段三蒸馏混合 Loss 反向传播正常。"""
    torch.manual_seed(3)
    model = _tiny_model().train()
    y = torch.randn(4, 48) * 10.0 + 50.0
    y[0, 3] = float("nan")
    y[1, 12:15] = float("nan")
    y[2, 40] = float("nan")

    y_norm, valid, _, _ = causal_prefix_norm(y, norm_len=8)
    x_in, v_in = y_norm[:, :-16], valid[:, :-16]
    targets = y_norm[:, 8:].unfold(1, size=16, step=8)
    t_valid = valid[:, 8:].unfold(1, size=16, step=8)

    preds = model(x_in, v_in)
    loss_sup = pinball_loss(preds, targets, t_valid, model.quantiles)
    assert torch.isfinite(loss_sup)

    # 模拟冻结老师输出，测试蒸馏混合 Loss
    fake_teacher = preds.detach() + 0.1
    loss_kd = distillation_loss(preds, fake_teacher, targets, t_valid, model.quantiles, alpha=0.5)
    assert torch.isfinite(loss_kd)
    loss_kd.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_forecast_arbitrary_length_and_rollout():
    """验证任意长度历史（不整除 p_in）与多轮滚动续写。"""
    torch.manual_seed(4)
    model = _tiny_model().eval()
    y_hist = torch.randn(2, 53) * 100.0 + 500.0  # 53 不能被 p_in=8 整除
    y_hist[0, 10] = float("nan")

    out = model.forecast(y_hist, horizon=37)     # 需要滚动 3 轮 (16 * 3 = 48 -> 截断到 37)
    assert out.shape == (2, 37, 9)
    assert torch.isfinite(out).all()
    assert (out[..., 1:] > out[..., :-1]).all()


def test_synthetic_data_and_overfit_smoke():
    """验证合成数据生成器、评价指标及 30 步微小拟合 Loss 明显下降。"""
    rng = np.random.default_rng(7)
    s, p = generate_one_series(128, rng, missing_rate_max=0.1, protect_prefix=8)
    assert s.shape == (128,)
    assert p >= 1

    val_h, val_f, _ = build_synthetic_val_set(8, context_len=64, horizon=32, p_in=8, seed=99)
    assert val_h.shape == (8, 64) and val_f.shape == (8, 32)
    assert not torch.isnan(val_f).any()

    # 用一条干净正弦波验证模型能在 30 步内有效学习
    torch.manual_seed(5)
    t = torch.linspace(0, 8 * np.pi, 48).unsqueeze(0).repeat(4, 1)
    y = torch.sin(t) * 20.0 + 100.0
    model = _tiny_model().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    y_norm, valid, _, _ = causal_prefix_norm(y, norm_len=8)
    x_in, v_in = y_norm[:, :-16], valid[:, :-16]
    targets = y_norm[:, 8:].unfold(1, size=16, step=8)
    t_valid = valid[:, 8:].unfold(1, size=16, step=8)

    first_loss, last_loss = None, None
    for _ in range(30):
        preds = model(x_in, v_in)
        loss = pinball_loss(preds, targets, t_valid, model.quantiles)
        if first_loss is None:
            first_loss = float(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    assert last_loss < first_loss * 0.6
    pred_fut = model.forecast(val_h, horizon=32)
    assert np.isfinite(compute_mase(pred_fut[..., model.median_idx], val_f, val_h, seasonality=1))
    assert np.isfinite(compute_wql(pred_fut, val_f, model.quantiles))


def test_causal_prefix_norm_leading_nan_fallback():
    """验证测试集左填充 NaN 超过前缀长度时，因果归一化仍能自动对齐首个有效观测段。"""
    y = torch.tensor(
        [[float("nan")] * 12 + [10.0, 10.0, 30.0, 30.0, 15.0, 15.0, 35.0, 35.0]],
        dtype=torch.float32,
    )
    y_norm, valid, mu, sigma = causal_prefix_norm(y, norm_len=4)
    assert torch.allclose(mu, torch.tensor([[20.0]]), atol=1e-4)
    assert torch.allclose(sigma, torch.tensor([[10.0]]), atol=1e-3)
    assert torch.allclose(y_norm[0, 12:16], torch.tensor([-1.0, -1.0, 1.0, 1.0]), atol=1e-3)
    assert valid[0, :12].sum().item() == 0.0


def test_real_corpus_cache_tsmixup_and_mixed_dataset(tmp_path):
    """验证扁平二进制缓存、短序列右补 NaN、TSMixup 混频及混合数据流。"""
    rng = np.random.default_rng(123)
    fake_corpus = {
        "domain_a": [np.sin(np.linspace(0, 20, 300)).astype(np.float32) * 50 + 100 for _ in range(5)],
        "domain_b": [np.cos(np.linspace(0, 10, 90)).astype(np.float32) * 10 + 5 for _ in range(5)],  # 短序列
    }
    cache_dir = save_corpus_cache(fake_corpus, tmp_path / "cache")
    pool = RealCorpusPool(cache_dir)

    crop = pool.sample_crop(seq_len=128, p_in=8, rng=rng)
    assert crop.shape == (128,)
    # 开头前缀绝不能全为空（短序列应右补 NaN 而非左补）
    assert np.isfinite(crop[:16]).sum() >= 8

    mixed = pool.sample_tsmixup(seq_len=128, p_in=8, rng=rng)
    assert mixed.shape == (128,)
    assert np.isfinite(mixed[:16]).sum() >= 8

    ds = MixedPretrainDataset(seq_len=128, p_in=8, real_cache_dir=cache_dir, real_ratio=0.7, tsmixup_prob=0.5)
    it = iter(ds)
    for _ in range(8):
        sample = next(it)
        assert sample.shape == (128,)
        assert torch.isfinite(sample).sum().item() >= 16


def test_leakage_guard_blocks_benchmark_overlap(tmp_path):
    """防泄漏护栏测试：尝试把 Zero-shot 考试集 ercot 放进训练语料必须直接报错拦截。"""
    with pytest.raises(ValueError, match="防泄漏拦截"):
        download_and_cache_train_corpus(tmp_path / "bad_cache", subsets=("m4_hourly", "ercot"))


def test_hybrid_distill_loss_both_student_shapes():
    """验证阶段三离线蒸馏 Loss 同时兼容 5.3M (p_in=16, p_out=64) 与 27.5M (p_in=32, p_out=128) 双架构。"""
    import importlib.util
    from pathlib import Path

    train_distill_path = Path(__file__).resolve().parents[1] / "scripts" / "train_distill.py"
    spec = importlib.util.spec_from_file_location("train_distill_mod", train_distill_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(9)
    hist = torch.randn(2, 512) * 50.0 + 300.0
    hist[0, 100:105] = float("nan")
    fut = torch.randn(2, 64) * 50.0 + 300.0
    # 模拟老师输出严格单调递增的 9 档分位数
    base = fut.unsqueeze(-1)
    offsets = torch.linspace(-20.0, 20.0, 9).view(1, 1, 9)
    teacher_q = base + offsets

    for p_in, p_out in [(16, 64), (32, 128)]:
        cfg = ModelConfig(p_in=p_in, p_out=p_out, norm_patches=4, d_model=32, n_heads=4, n_layers=2, dropout=0.0)
        student = NanoTSFM(cfg).train()
        total, sup_l, kd_l = mod.compute_hybrid_distill_loss(
            student, hist, fut, teacher_q, alpha=0.6, quantiles=cfg.quantiles
        )
        assert torch.isfinite(total) and torch.isfinite(sup_l) and torch.isfinite(kd_l)
        total.backward()
        for p in student.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


