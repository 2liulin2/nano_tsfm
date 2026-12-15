"""开源大厂老师封装（阶段三离线蒸馏与上限对照用）。

默认封装 Amazon `Chronos-Bolt-Base`（205M 参数，Apache-2.0 协议），
自动兼容 `chronos-forecasting` 1.x 与 2.x 的接口差异，并在 T4 上避免 T5 FP16 数值溢出。
"""

import inspect
from typing import Sequence

import torch


class ChronosBoltTeacher:
    """可插拔老师适配器：输入历史张量 [B, L]，输出 [B, H, K] 原始量纲分位数预测。"""

    def __init__(
        self,
        model_id: str = "amazon/chronos-bolt-base",
        device: str | torch.device | None = None,
    ):
        from chronos import BaseChronosPipeline

        self.model_id = model_id
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(device)

        # T5/Chronos-Bolt 在 T4 上用 FP16 容易溢出，因此 L4/A100 用 BF16，T4/CPU 用 FP32（仅占 ~0.8GB 显存）
        if self.device.startswith("cuda") and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        self.dtype = dtype
        self.pipeline = BaseChronosPipeline.from_pretrained(
            model_id,
            device_map=self.device,
            torch_dtype=dtype,
        )

        # 检查当前安装的 chronos-forecasting 是 1.x (context=) 还是 2.x (inputs=)
        sig = inspect.signature(self.pipeline.predict_quantiles)
        self._input_kwarg = "inputs" if "inputs" in sig.parameters else "context"

    @torch.no_grad()
    def predict_quantiles(
        self,
        history: torch.Tensor,
        horizon: int,
        quantiles: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ) -> torch.Tensor:
        """批量预测分位数，返回 CPU float32 张量 [B, horizon, K]。"""
        ctx = history.detach().cpu().to(torch.float32)
        kwargs = {
            self._input_kwarg: ctx,
            "prediction_length": int(horizon),
            "quantile_levels": [float(q) for q in quantiles],
        }
        q_out, _ = self.pipeline.predict_quantiles(**kwargs)

        # 兼容 2.x 可能返回 list[Tensor] 的情况
        if isinstance(q_out, (list, tuple)):
            q_out = torch.stack([t.squeeze(0) if t.ndim == 3 and t.shape[0] == 1 else t for t in q_out], dim=0)
        q_out = q_out.detach().cpu().to(torch.float32)

        # 统一输出形状为 [B, horizon, K]
        if q_out.ndim == 2:
            q_out = q_out.unsqueeze(0)
        if q_out.shape[1] == len(quantiles) and q_out.shape[2] == horizon:
            q_out = q_out.transpose(1, 2)
        return q_out
