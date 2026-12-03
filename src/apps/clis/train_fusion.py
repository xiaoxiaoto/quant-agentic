"""两阶段融合模型训练与 SQLite 注册命令行入口。

用法示例：
    uv run python -m src.apps.clis.train_fusion --instrument CZBANK_GOLD --horizons 4h 1d 1w
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence

import numpy as np

from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.contracts.enums.trading import HoldingPeriod
from src.runtime.bootstrap import RuntimeBootstrap

logger = LogManager.get_logger(__name__)


@LogManager.trace_class(level="INFO")
class FusionTrainCommand:
    """从 SQLite PIT 因子库读取严格 OOF 样本，训练并注册多模型融合头。"""

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """构建两阶段融合模型训练参数解析器。"""
        parser = argparse.ArgumentParser(
            prog="quant-agentic-train-fusion",
            description="从 SQLite factor_snapshots 读取 OOF 因子并训练注册 FusionModelAgent",
        )
        parser.add_argument("--instrument", default="CZBANK_GOLD", help="目标标的编码（默认 CZBANK_GOLD）")
        parser.add_argument("--bar-freq", default="60m", help="因子聚合频率（默认 60m）")
        parser.add_argument("--horizons", nargs="+", default=["4h", "1d", "1w"], help="训练持有期列表")
        parser.add_argument("--rounds", type=int, default=120, help="LightGBM 迭代轮数")
        parser.add_argument("--dropout", type=float, default=0.15, help="底座因子组随机置空比例")
        parser.add_argument("--experiment-code", default="E06", help="消融实验代号（默认 E06）")
        parser.add_argument("--promote", action="store_true", help="训练校验通过后立即晋升为 Champion")
        return parser

    @classmethod
    def run(cls, argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
        """执行从 SQLite OOF 因子库到融合模型注册的闭环流程。"""
        args = cls.build_parser().parse_args(list(argv) if argv is not None else None)
        RuntimeBootstrap.prepare_native_runtime()
        from src.runtime.dependencies import RuntimeDependencies

        resolved = settings or Settings(timesfm_enabled=False, news_enabled=False, live_quotes_enabled=False)
        runtime = RuntimeDependencies(resolved)
        try:
            horizons = [HoldingPeriod(h) for h in args.horizons]
            samples_by_horizon: dict[HoldingPeriod, tuple[np.ndarray, np.ndarray]] = {}
            timestamps_by_horizon: dict[HoldingPeriod, tuple[list, list]] = {}
            feature_names: list[str] = []
            for horizon in horizons:
                series = runtime.factor_store.load_series(
                    instrument_id=args.instrument,
                    bar_freq=args.bar_freq,
                    horizon=horizon,
                    is_oof=True,
                )
                labeled = [
                    item
                    for item in series
                    if item.label_net_return is not None or item.factors.get("label_net_return") is not None
                ]
                if len(labeled) < 12:
                    continue
                if not feature_names:
                    feature_names = sorted(k for k in labeled[0].factors if k != "label_net_return")
                x_rows = [[labeled_item.factors.get(name) for name in feature_names] for labeled_item in labeled]
                y_rows = [
                    float(
                        labeled_item.label_net_return
                        if labeled_item.label_net_return is not None
                        else (labeled_item.factors.get("label_net_return") or 0.0)
                    )
                    for labeled_item in labeled
                ]
                samples_by_horizon[horizon] = (
                    np.asarray(x_rows, dtype=np.float64),
                    np.asarray(y_rows, dtype=np.float64),
                )
                if all(item.label_available_at is not None for item in labeled):
                    timestamps_by_horizon[horizon] = (
                        [item.as_of for item in labeled],
                        [item.label_available_at for item in labeled if item.label_available_at is not None],
                    )
            if not samples_by_horizon:
                raise ValueError(f"SQLite factor_snapshots 中缺少标的 {args.instrument} 的已标注 OOF 训练因子")
            _, entry = runtime.fusion_training.train_and_register_fusion(
                instrument_id=args.instrument,
                feature_names=feature_names,
                samples_by_horizon=samples_by_horizon,
                sample_timestamps_by_horizon=timestamps_by_horizon or None,
                group_dropout_rate=args.dropout,
                num_boost_round=args.rounds,
                experiment_code=args.experiment_code,
            )
            payload = entry.model_dump(mode="json")
            if args.promote:
                payload["promote"] = runtime.model_registry.promote(entry.model_id)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        finally:
            asyncio.run(runtime.close())

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        """命令行主入口。"""
        raise SystemExit(cls.run(argv))


if __name__ == "__main__":
    FusionTrainCommand.main()
