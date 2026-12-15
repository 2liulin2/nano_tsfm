# Nano-TSFM：从 0 搭建的时序基础模型（纯预训练 & 离线蒸馏对照实验）

> 一个干净、可读、可复现的 **PyTorch 原生时序基础模型（Time Series Foundation Model）** 开源工程：  
> 采用主流 **Patch + Causal Decoder-only（RMSNorm / RoPE / SwiGLU / FlashAttention）+ 单调 9 分位数头** 架构，在单卡 **Google Colab（T4 / L4 / A100）** 上完整跑通 **“纯合成从 0 预训练 → 多领域真实语料 + TSMixup 预训练 → 跨架构离线知识蒸馏”** 三阶段闭环。

---

## 核心实验结果（4 个严格未见真实数据集 Zero-Shot 总榜单）

评测基准采用 4 个**既未出现在本模型训练集中、也未出现在 Chronos 预训练集中**的跨领域真实公开数据集：  
`ercot`（美国德州电网小时负荷）、`monash_traffic`（高速小时车流，128 传感器）、`exchange_rate`（多国日度汇率）、`monash_australian_electricity`（澳洲 30 分钟电力需求），按行业标准计算 4 域**几何平均（GeoMean）MASE 与 WQL**（越低越好）：

![Nano-TSFM Final Zero-Shot Leaderboard](assets/final_leaderboard.png)

| 模型 | 参数量 | 相对老师压缩比 | `GeoMean MASE` ↓ | `GeoMean WQL` ↓ | 80% 区间覆盖率 | 关键结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Seasonal Naive`（照抄上一周期） | 0.0M | — | `1.688` | `0.075` | — | 传统强基线 |
| **Phase 1**：纯合成从 0 预训练 | 5.3M | 39× | `1.980` | `0.076` | `62.8%` | 纯模拟题学会周期与尺度不变性，但面对无周期汇率偏弱 |
| **Phase 2**：真实多域 + TSMixup + 合成 | 27.5M | 7.5× | `1.505` | `0.051` | `60.0%` | **全面击败基线！** WQL 暴降 32%，但部分数据集区间略偏窄 |
| **Phase 3**：离线蒸馏小学生（从 0 训） | **5.3M** | **39×** | **`1.524`** | **`0.055`** | `59.7%` | **39 倍压缩！** 5.3M 几乎打平大它 5 倍的纯从 0 预训练 27.5M |
| **Phase 3**：离线蒸馏主力（热启动校准） | **27.5M** | **7.5×** | **`1.328`** | **`0.044`** | **`66.8%`** | **7.5 倍压缩拿下大厂旗舰 88.6% 概率收益**，区间覆盖显著改善 |
| `Teacher: Chronos-Bolt-Base` | 205.0M | 1× | `1.156` | `0.040` | `78.5%` | 亚马逊开源旗舰参考上限 |

### 实验核心发现
1. **数据多样性决定真实世界泛化**：Phase 1（纯合成）在强周期数据上表现优异，但在近随机游走的金融汇率上误差偏高；Phase 2 加入 6 个跨领域真实公开集 + TSMixup 混频后，综合 WQL 下降 **34%**，一举超越 `Seasonal Naive` 基线。
2. **跨流派黑盒离线蒸馏极高性价比**：老师 `Chronos-Bolt-Base (205M)` 为 **Encoder-Decoder** 架构，学生 `Nano-TSFM` 为 **Causal Decoder-only** 架构；仅凭 `20,000` 条离线 9 分位数软标签题库（T4 仅需 ~2 分钟生成，卸载老师后零额外显存），即让 `5.3M` 小学生逼近纯从 0 `27.5M`，并让 `27.5M` 主力模型将 WQL 推进至 **`0.044`**（距离 205M 旗舰 `0.040` 仅差 `0.004`）。

---

## 真实世界 Zero-Shot 预测可视化展示

- **美国德州电网 `ercot`（完全未见）**：准确捕捉周末低谷向工作日高峰的反弹形态与波峰相位  
  ![ERCOT Zero-Shot Forecast](assets/ercot_zeroshot.png)

- **旧金山高速车流 `monash_traffic`（128 传感器，完全未见）**：精准拟合早晚高峰双驼峰波形，80% 区间实际覆盖率达 **83.8%**，单条推理仅 **0.74 ms**  
  ![Traffic Zero-Shot Forecast](assets/traffic_zeroshot.png)

---

## 模型架构亮点

```text
原始序列 y [B, L] (含 NaN)
  └─> 前缀因果归一化 (Causal Prefix Norm：绝不偷看未来 + 尺度平移不变 + 左填充 NaN 兜底)
        └─> 非对称切块 Patchify [B, N, 2*P_in] (数值 + 缺失开关) -> ResidualBlock
              └─> N 层 Causal Decoder Block (Pre-RMSNorm + RoPE + FlashAttention SDPA + SwiGLU)
                    └─> 单调分位数头 (q_k = q_0 + cumsum(Softplus(delta_j))，100% 杜绝分位数交叉)
                          ├─> 训练：并行多步 Pinball Loss (+ 阶段三离线老师 SmoothL1 蒸馏对齐)
                          └─> 推理：任意步长滚动续写 forecast() + 逆变换还原真实量纲
```

---

## 一键在 Google Colab 复现全部三阶段

| 阶段 | 内容说明 | 一键打开 Colab |
| :--- | :--- | :--- |
| **Phase 1** | 15 分钟纯合成数据闭环预训练（5.3M）与出图验证 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2liulin2/nano_tsfm/blob/main/notebooks/colab_phase1_quickstart.ipynb) |
| **Phase 2** | 6 域真实语料 + TSMixup 预训练（27.5M）+ 真实 Zero-Shot 评测 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2liulin2/nano_tsfm/blob/main/notebooks/colab_phase2_real_pretrain.ipynb) |
| **Phase 3** | `Chronos-Bolt-Base` 摸底 + 离线造题 + 双学生蒸馏与终极总榜单 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2liulin2/nano_tsfm/blob/main/notebooks/colab_phase3_distillation.ipynb) |

---

## 目录导航

```text
nano_tsfm/
├── assets/                          # README 展示用榜单与真实预测可视化图
├── configs/                         # 算力与任务配置（local_debug / colab_synth_fast / colab_base_25m / distill_5m / distill_25m）
├── notebooks/                       # 三阶段一键 Colab 运行笔记本
├── scripts/
│   ├── prepare_real_data.py         # 拉取并构建 6 域真实语料 memmap 高速缓存（内置防考试集泄漏护栏）
│   ├── train.py                     # 阶段一/二训练入口（BF16/FP16 自动适配 + Drive 自动断点续训）
│   ├── eval_benchmark.py            # 4 个严格未见真实数据集 Zero-Shot 基准评测
│   ├── eval_teacher.py              # 大厂老师 Chronos-Bolt-Base 同台摸底评测
│   ├── generate_distill_cache.py    # 离线批量生成老师 9 分位数软标签缓存（5.3M & 27.5M 共用）
│   └── train_distill.py             # 阶段三离线混合蒸馏训练入口（支持从 0 蒸馏 & 热启动校准）
├── src/nano_tsfm/
│   ├── config.py                    # YAML 强类型配置数据类
│   ├── model.py                     # NanoTSFM 核心模型与因果归一化
│   ├── losses.py                    # Pinball Loss、蒸馏混合 Loss、MASE / WQL 尺度无关指标
│   ├── teacher.py                   # Chronos-Bolt 老师适配器（兼容 1.x / 2.x）
│   ├── eval_viz.py                  # Zero-Shot 评测与 2x2 置信区间可视化
│   └── data/                        # 积木拼盘合成生成器 + 真实语料池 & TSMixup
└── tests/test_nano_tsfm.py          # 10 项核心单测（防泄漏、严格因果、分位数不交叉、NaN 抗造、缓存与蒸馏）
```

## 本地快速验证

```powershell
pip install -e ".[dev]"
pytest -v
python scripts/train.py --config configs/local_debug.yaml
```

## 后续探索方向
- [ ] **多师合体蒸馏（Ensemble KD）**：融合 `Chronos-Bolt-Base` + `TimesFM 2.0` 双老师软标签，进一步缩小与 200M 旗舰差距
- [ ] **推理期共形分位数校准（CQR）**：零重训成本将 80% 区间覆盖率精准校准至 78%~80%
- [ ] **生成式输出头对比（Flow Matching / 仿 Sundial）**：对比“分位数平滑包络带”与“生成式随机锯齿轨迹”在高频波动场景的表现
- [ ] **外生协变量注入**：引入未来已知协变量（天气预报 / 节假日）微调适配能力
