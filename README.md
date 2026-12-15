# Nano-TSFM：从 0 搭建的时序基础模型（Colab Pro 友好）

> 采用当前最主流的 **Patch + Causal Decoder-only（RoPE / RMSNorm / SwiGLU / FlashAttention）+ 单调多分位数头** 架构，支持 **纯从 0 预训练** 与后续 **大厂模型离线蒸馏对照实验**。

## 项目路线图
- **阶段一（已完成）**：干净工程骨架 + 积木拼盘合成数据生成器 + 本地防泄漏/因果单测 + Colab Pro 15 分钟纯合成预训练（5.2M 参数达成 `MASE=0.671`）。
- **阶段二（已完成）**：接入 Hugging Face 6 个跨领域真实公开语料 + TSMixup 混频增强 + ~27.5M 参数预训练 + 4 个严格未见真实数据集 Zero-Shot 基准评测（`GeoMean MASE=1.505` / `WQL=0.051`，全面胜过 Seasonal Naive 基线）。
- **阶段三（当前）**：接入开源大厂老师 `Chronos-Bolt-Base (205M)` 评测上限 + 离线软标签缓存 + 双按钮学生蒸馏（5.3M 40 倍压缩 & 27.5M 高精度校准）与 6 选手终极对比总表。

## 目录结构
- `configs/`：不同算力档位的 YAML 配置（本地调试 / 阶段一 5.2M / 阶段二 26M 主力）
- `src/nano_tsfm/model.py`：核心模型（因果归一化、RoPE、RMSNorm、SwiGLU、FlashAttention、单调分位数头、滚动预测）
- `src/nano_tsfm/losses.py`：Pinball 分位数损失、MASE/WQL 指标（已预留蒸馏混合 Loss 接口）
- `src/nano_tsfm/data/synthetic.py`：零硬盘占用的在线合成时序生成器 + 固定验证集
- `src/nano_tsfm/data/real_corpus.py`：Hugging Face 多领域真实语料扁平二进制缓存 + TSMixup 混合数据集
- `src/nano_tsfm/eval_viz.py`：Zero-shot 指标评测与预测区间出图
- `scripts/prepare_real_data.py`：一键下载并缓存阶段二 6 个多领域真实预训练语料
- `scripts/train.py`：支持 BF16、混合预训练、梯度裁剪、Google Drive 自动断点续训（`--resume auto`）的训练入口
- `scripts/eval_benchmark.py`：4 个严格未见真实公开数据集 Zero-shot 基准评测（输出总成绩单 + 对比图）
- `notebooks/colab_phase1_quickstart.ipynb`：阶段一 Colab Pro 笔记本
- `notebooks/colab_phase2_real_pretrain.ipynb`：阶段二 Colab Pro 笔记本（含阶段一 vs 阶段二真实盲测对比）
- `tests/test_nano_tsfm.py`：防泄漏、严格因果、单调不交叉、NaN 鲁棒性、缓存与混频单测

## 快速开始（本地验证）
```powershell
cd d:\Gemini\nano_tsfm
pip install -e ".[dev]"
pytest -v
python scripts/train.py --config configs/local_debug.yaml
```

## 快速开始（Colab Pro 15 分钟出图）
直接打开 `notebooks/colab_phase1_quickstart.ipynb` 上传到 Google Colab（运行时选择 **L4** 或 **A100 GPU**），按单元格顺序运行即可。
