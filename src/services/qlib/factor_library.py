"""Qlib 表达式因子库与银行扣费净收益标签生成器。"""

from __future__ import annotations

import ast
import math
import re
from typing import ClassVar, Literal

from src.commons.logging import LogManager
from src.contracts.domains.product import FeeRule
from src.contracts.domains.qlib import (
    QLIB_BARS_PER_HOUR,
    QlibFactorPreset,
    QlibFactorSpec,
    QlibLabelMode,
    QlibModelFrequency,
)
from src.contracts.enums.trading import HoldingPeriod

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class QlibFactorLibrary:
    """管理黄金核心因子集、轻量 Alpha158 因子集与银行扣费净收益标签表达式。"""

    _HORIZON_STEPS_1H: ClassVar[dict[HoldingPeriod, int]] = {
        HoldingPeriod.H1: 1,
        HoldingPeriod.H4: 4,
        HoldingPeriod.D1: 23,
        HoldingPeriod.D3: 68,
        HoldingPeriod.W1: 114,
        HoldingPeriod.W2: 227,
        HoldingPeriod.M1: 454,
    }
    _HORIZON_STEPS_DAY: ClassVar[dict[HoldingPeriod, int]] = {
        HoldingPeriod.H1: 1,
        HoldingPeriod.H4: 1,
        HoldingPeriod.D1: 1,
        HoldingPeriod.D3: 3,
        HoldingPeriod.W1: 5,
        HoldingPeriod.W2: 10,
        HoldingPeriod.M1: 21,
    }

    _CUSTOM_OPERATORS: ClassVar[frozenset[str]] = frozenset(
        {
            "Abs",
            "Sign",
            "Log",
            "Mask",
            "ChangeInstrument",
            "Not",
            "Power",
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Greater",
            "Less",
            "Gt",
            "Ge",
            "Lt",
            "Le",
            "Eq",
            "Ne",
            "And",
            "Or",
            "If",
            "Ref",
            "Mean",
            "Sum",
            "Std",
            "Var",
            "Skew",
            "Kurt",
            "Max",
            "IdxMax",
            "Min",
            "IdxMin",
            "Quantile",
            "Med",
            "Mad",
            "Rank",
            "Count",
            "Delta",
            "Slope",
            "Rsquare",
            "Resi",
            "WMA",
            "EMA",
            "Corr",
            "Cov",
        }
    )
    _CUSTOM_SYNTAX: ClassVar[tuple[type[ast.AST], ...]] = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        ast.Constant,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.BitAnd,
        ast.BitOr,
        ast.Invert,
        ast.UAdd,
        ast.USub,
        ast.Gt,
        ast.GtE,
        ast.Lt,
        ast.LtE,
        ast.Eq,
        ast.NotEq,
    )

    @classmethod
    def _validate_custom_expression(cls, expression: str) -> None:
        """在表达式交给 Qlib 之前校验每个操作符和移位参数。"""
        fields = set(re.findall(r"\$[a-zA-Z_][a-zA-Z_0-9]*", expression))
        rewritten = re.sub(r"\$([a-zA-Z_][a-zA-Z_0-9]*)", r"__field_\1", expression)
        try:
            tree = ast.parse(rewritten, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"无效的 Qlib 因子表达式：{expression}") from exc
        names = cls._CUSTOM_OPERATORS | {f"__field_{field[1:]}" for field in fields}
        for node in ast.walk(tree):
            if not isinstance(node, cls._CUSTOM_SYNTAX) or (isinstance(node, ast.Name) and node.id not in names):
                raise ValueError(f"Qlib 自定义因子包含不支持的语法或操作符：{expression}")
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and not re.fullmatch(r"[a-zA-Z_0-9.-]+", node.value)
            ):
                raise ValueError(f"Qlib 自定义因子的字符串只能使用标的编码字符：{expression}")
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Name) or node.func.id not in cls._CUSTOM_OPERATORS:
                raise ValueError(f"Qlib 自定义因子包含不支持的操作符：{expression}")
            if node.func.id in {"Ref", "Delta"}:
                shift = node.args[1] if len(node.args) == 2 else None
                if isinstance(shift, ast.UnaryOp) and isinstance(shift.op, ast.UAdd):
                    shift = shift.operand
                if not isinstance(shift, ast.Constant) or type(shift.value) is not int or shift.value < 0:
                    raise ValueError(f"Qlib 自定义因子的 Ref/Delta 位移必须为非负整数，禁止引用未来数据：{expression}")

    @classmethod
    def _gold_core_specs(cls, freq: QlibModelFrequency) -> list[QlibFactorSpec]:
        bph = QLIB_BARS_PER_HOUR.get(freq, 0)
        if bph > 0:
            # 日内周期按每小时 K 线根数从 60 分钟口径等比换算
            step_1d, step_3d, step_1w = 23 * bph, 68 * bph, 114 * bph
            vol_scale = f"{math.sqrt(8760.0 * bph):.4f}"
            vol_win = 24 * bph
        else:
            step_1d, step_3d, step_1w = 1, 3, 5
            vol_scale = "19.1049"
            vol_win = 20
        return [
            QlibFactorSpec(
                name="return_1d",
                expression=f"($bid / Ref($bid, {step_1d}) - 1)",
                description="近 1 日动量收益率（与 FeatureSet.return_1d 对齐）",
            ),
            QlibFactorSpec(
                name="return_3d",
                expression=f"($bid / Ref($bid, {step_3d}) - 1)",
                description="近 3 日动量收益率（与 FeatureSet.return_3d 对齐）",
            ),
            QlibFactorSpec(
                name="return_1w",
                expression=f"($bid / Ref($bid, {step_1w}) - 1)",
                description="近 1 周动量收益率（与 FeatureSet.return_1w 对齐）",
            ),
            QlibFactorSpec(
                name="realized_volatility",
                expression=f"(Std($bid / Ref($bid, 1) - 1, {vol_win}) * {vol_scale})",
                description="近期已实现年化波动率",
            ),
            QlibFactorSpec(
                name="atr",
                expression="Std($bid, 20)",
                description="近 20 期价格标准差波幅代理",
            ),
            QlibFactorSpec(
                name="spread",
                expression="$spread",
                description="银行实时买卖点差",
            ),
            QlibFactorSpec(
                name="spread_pct",
                expression="$spread_pct",
                description="点差占中间价比例",
            ),
            QlibFactorSpec(
                name="bank_basis",
                expression="$bank_basis",
                description="银行报价相对基准金价基差",
            ),
            QlibFactorSpec(
                name="hours_to_weekend_close",
                expression="$hours_to_weekend_close",
                description="距离周末闭市剩余小时数",
            ),
            QlibFactorSpec(
                name="hours_since_open",
                expression="$hours_since_open",
                description="距离本周开盘已过小时数",
            ),
            QlibFactorSpec(
                name="is_weekend_risk_window",
                expression="$is_weekend_risk_window",
                description="是否处于周末闭市风控窗口",
            ),
        ]

    @classmethod
    def _alpha158_lite_specs(cls) -> list[QlibFactorSpec]:
        return [
            QlibFactorSpec(name="kmid", expression="($close - $open) / $open", description="K 线实体涨跌幅"),
            QlibFactorSpec(name="klen", expression="($high - $low) / $open", description="K 线振幅占比"),
            QlibFactorSpec(name="roc_5", expression="Ref($close, 5) / $close - 1", description="5 期价格变化率"),
            QlibFactorSpec(name="roc_10", expression="Ref($close, 10) / $close - 1", description="10 期价格变化率"),
            QlibFactorSpec(name="roc_20", expression="Ref($close, 20) / $close - 1", description="20 期价格变化率"),
            QlibFactorSpec(name="ma_5", expression="Mean($close, 5) / $close", description="5 期均线偏离度"),
            QlibFactorSpec(name="ma_20", expression="Mean($close, 20) / $close", description="20 期均线偏离度"),
            QlibFactorSpec(name="std_10", expression="Std($close, 10) / $close", description="10 期相对波动率"),
            QlibFactorSpec(name="std_20", expression="Std($close, 20) / $close", description="20 期相对波动率"),
            QlibFactorSpec(
                name="rsv_20",
                expression="($close - Min($low, 20)) / (Max($high, 20) - Min($low, 20) + 1e-12)",
                description="20 期价格通道位置 RSV",
            ),
        ]

    @classmethod
    def _au9999_timing_specs(cls) -> list[QlibFactorSpec]:
        """精选 Au99.99 单品种择时 16 因子（趋势动量 + 波动突破 + 外盘/宏观驱动，剔除成交量噪音）。"""
        return [
            QlibFactorSpec(name="roc_5", expression="Ref($close, 5) / $close - 1", description="5 日动量变化率"),
            QlibFactorSpec(name="roc_20", expression="Ref($close, 20) / $close - 1", description="20 日动量变化率"),
            QlibFactorSpec(name="ma_5", expression="Mean($close, 5) / $close - 1", description="5 日均线偏离度"),
            QlibFactorSpec(name="ma_20", expression="Mean($close, 20) / $close - 1", description="20 日均线偏离度"),
            QlibFactorSpec(name="beta_10", expression="Slope($close, 10) / $close", description="10 日线性趋势斜率"),
            QlibFactorSpec(name="rsqr_10", expression="Rsquare($close, 10)", description="10 日线性趋势拟合度"),
            QlibFactorSpec(name="beta_20", expression="Slope($close, 20) / $close", description="20 日线性趋势斜率"),
            QlibFactorSpec(name="rsqr_20", expression="Rsquare($close, 20)", description="20 日线性趋势拟合度"),
            QlibFactorSpec(name="std_10", expression="Std($close, 10) / $close", description="10 日相对波动率"),
            QlibFactorSpec(name="std_20", expression="Std($close, 20) / $close", description="20 日相对波动率"),
            QlibFactorSpec(name="klen", expression="($high - $low) / $open", description="日内振幅占比"),
            QlibFactorSpec(
                name="rsv_20",
                expression="($close - Min($low, 20)) / (Max($high, 20) - Min($low, 20) + 1e-12)",
                description="20 日价格通道突破位置 RSV",
            ),
            QlibFactorSpec(name="xau_ret", expression="$xau_ret", description="隔夜伦敦金 XAUUSD 收益率（PIT 对齐）"),
            QlibFactorSpec(name="usdcny_ret", expression="$usdcny_ret", description="美元兑人民币日收益率（PIT 对齐）"),
            QlibFactorSpec(name="dxy_ret", expression="$dxy_ret", description="美元指数 DXY 日收益率（PIT 对齐）"),
            QlibFactorSpec(
                name="us10y_diff",
                expression="$us10y_diff",
                description="10 年期美债收益率日变动（PIT 对齐）",
            ),
        ]

    @classmethod
    def horizon_steps(cls, horizon: HoldingPeriod, freq: QlibModelFrequency) -> int:
        """返回目标持有期在给定数据频率下的前瞻步数。"""
        bph = QLIB_BARS_PER_HOUR.get(freq, 0)
        if bph > 0:
            return cls._HORIZON_STEPS_1H[horizon] * bph
        return cls._HORIZON_STEPS_DAY[horizon]

    @classmethod
    def get_factors(
        cls,
        preset: QlibFactorPreset,
        *,
        freq: QlibModelFrequency,
        custom_expressions: dict[str, str] | None = None,
    ) -> list[QlibFactorSpec]:
        """根据预设名称与可选自定义表达式返回 Qlib 因子定义列表。"""
        if preset == "gold_core":
            return cls._gold_core_specs(freq)
        if preset == "alpha158_lite":
            return cls._alpha158_lite_specs()
        if preset == "au9999_timing":
            return cls._au9999_timing_specs()
        specs = [
            QlibFactorSpec(name=name.strip(), expression=expr.strip(), description="用户自定义 Qlib 表达式因子")
            for name, expr in (custom_expressions or {}).items()
            if name.strip() and expr.strip()
        ]
        if not specs:
            raise ValueError("custom 因子预设必须提供至少一个自定义表达式")
        for spec in specs:
            cls._validate_custom_expression(spec.expression)
        return specs

    @classmethod
    def build_net_return_label_expression(
        cls,
        *,
        horizon: HoldingPeriod,
        freq: QlibModelFrequency,
        fee_rule: FeeRule,
        source_type: Literal["local_sqlite", "external_qlib"],
        spread_pct: float = 0.002,
        label_mode: QlibLabelMode = "net",
    ) -> str:
        """构造扣除双边点差与买卖手续费的前瞻净收益标签表达式，或原始毛收益标签表达式。"""
        step = cls.horizon_steps(horizon, freq)
        if label_mode == "gross":
            return f"(Ref($close, -{step}) / $close - 1)"
        buy_mult = 1.0 + fee_rule.buy_fee_rate
        sell_mult = 1.0 - fee_rule.sell_fee_rate
        if source_type == "local_sqlite":
            return f"((Ref($bid, -{step}) * {sell_mult:.8f}) / ($ask * {buy_mult:.8f}) - 1)"
        half = spread_pct / 2.0
        entry_mult = (1.0 + half) * buy_mult
        exit_mult = (1.0 - half) * sell_mult
        return f"((Ref($close, -{step}) * {exit_mult:.8f}) / ($close * {entry_mult:.8f}) - 1)"
