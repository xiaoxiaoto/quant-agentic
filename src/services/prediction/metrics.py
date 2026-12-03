"""多模型预测与回测公共统计指标计算工具。"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import spearmanr

from src.commons.logging import LogManager

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class CorrelationMetrics:
    """统一计算预测序列与真实收益之间的 Pearson IC 与 Spearman Rank IC。"""

    @staticmethod
    def ic_and_rank_ic(pred: np.ndarray, actual: np.ndarray) -> tuple[float | None, float | None]:
        """计算信息系数（IC）与排序信息系数（Rank IC），样本不足或常量序列返回 (None, None)。"""
        if len(pred) < 3 or float(np.std(pred)) < 1e-15 or float(np.std(actual)) < 1e-15:
            return None, None
        ic = float(np.corrcoef(pred, actual)[0, 1])
        rank = float(getattr(spearmanr(pred, actual), "statistic", float("nan")))
        return (ic if math.isfinite(ic) else None, rank if math.isfinite(rank) else None)
