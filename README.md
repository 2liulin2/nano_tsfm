# Nano-TSFM：从 0 搭建的时序基础模型（Colab Pro 友好）

> 采用当前最主流的 **Patch + Causal Decoder-only（RoPE / RMSNorm / SwiGLU / FlashAttention）+ 单调多分位数头** 架构，支持 **纯从 0 预训练** 与后续 **大厂模型离线蒸馏对照实验**。

## 项目路线图
- **阶段一（当前）**：干净工程骨架 + 积木拼盘合成数据生成器 + 本地防泄漏/因果单测 + Colab Pro 15 分钟快速出图验证。
- **阶段二（规划中）**：接入 Hugging Face 真实多领域语料 + TSMixup 混合增强 + ~25M 参数完整预训练。
- **阶段三（规划中）**：同一套学生骨架接入 `Chronos-Bolt` / `TimesFM` 离线蒸馏，在 Zero-shot 基准上做公平对照实验。

## 目录结构
- `configs/`：不同算力档位的 YAML 配置（本地 CPU 调试 / Colab Pro 15 分钟速验 / 25M 正式版）
- `src/nano_tsfm/model.py`：核心模型（因果归一化、RoPE、因果注意力、单调分位数头、滚动预测）
- `src/nano_tsfm/losses.py`：Pinball 分位数损失、MASE/WQL 指标（已预留蒸馏混合 Loss 接口）
- `src/nano_tsfm/data/synthetic.py`：零硬盘占用的在线合成时序生成器 + 固定验证集
- `src/nano_tsfm/eval_viz.py`：对比“照抄昨天法（Seasonal Naive）”的 MASE 评测 + 预测区间出图
- `scripts/train.py`：支持 BF16、梯度裁剪、Google Drive 自动断点续训（`--resume`）的训练入口
- `notebooks/colab_phase1_quickstart.ipynb`：一键上传 Colab Pro 运行的笔记本
- `tests/test_nano_tsfm.py`：防泄漏、严格因果、单调不交叉、NaN 鲁棒性与端到端单测

## 快速开始（本地验证）
```powershell
cd d:\Gemini\nano_tsfm
pip install -e ".[dev]"
pytest -v
python scripts/train.py --config configs/local_debug.yaml
```

## 快速开始（Colab Pro 15 分钟出图）
直接打开 `notebooks/colab_phase1_quickstart.ipynb` 上传到 Google Colab（运行时选择 **L4** 或 **A100 GPU**），按单元格顺序运行即可。
