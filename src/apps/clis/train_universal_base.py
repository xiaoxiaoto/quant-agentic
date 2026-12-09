"""TimesFM / Kronos LoRA 通用底座离线微调与注册命令行入口。

用法示例：
    uv run python -m src.apps.clis.train_universal_base --cutoff 2026-06-01T00:00:00+00:00
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.contracts.schemas.universal_base import UniversalBaseTrainRequest
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.runtime.base_model_dependencies import BaseModelDependencies
from src.runtime.bootstrap import RuntimeBootstrap
from src.services.prediction.universal_base_trainer import UniversalBaseTrainer

logger = LogManager.get_logger(__name__)


class _UniversalBaseArgumentParser(argparse.ArgumentParser):
    """要求 --cutoff 或 --research-run 至少提供其一的参数解析器。"""

    def parse_args(  # type: ignore[override]
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        parsed = super().parse_args(args, namespace)
        assert parsed is not None
        if not getattr(parsed, "cutoff", None) and not getattr(parsed, "research_run", None):
            self.error("必须提供 --cutoff 或 --research-run")
        return parsed


@LogManager.trace_class(level="INFO")
class UniversalBaseTrainCommand:
    """混合多品种多周期 K 线，离线微调并登记 TimesFM / Kronos LoRA 通用底座。"""

    @classmethod
    def _build_trainer(
        cls,
        resolved: Settings,
        *,
        source_db_path: Path | None = None,
        registry_db_path: Path | None = None,
        models_root: Path | None = None,
    ) -> UniversalBaseTrainer:
        """复用离线 BaseModelDependencies 构造通用底座训练器，显式分离只读源库与隔离注册库。"""
        market_bars = MarketBarRepository(
            source_db_path or resolved.database_path,
            read_only=source_db_path is not None,
        )
        registry = (
            ModelRegistryRepository(registry_db_path)
            if registry_db_path is not None
            else ModelRegistryRepository(resolved.database_path)
        )
        base_deps = BaseModelDependencies(resolved, model_registry_repo=registry)
        return UniversalBaseTrainer(
            market_bars=market_bars,
            registry=registry,
            models_root=models_root or (resolved.resolved_data_dir / "models"),
            timesfm_agent=base_deps.timesfm,
            kronos_agent=base_deps.kronos,
        )

    @classmethod
    def _ensure_isolated_kronos_assets(cls, run_dir: Path, resolved: Settings) -> None:
        """若研究目录尚无 Kronos 资产配置，则从已有隔离资产目录复制指向本地缓存的 active_assets.json。"""
        target = run_dir / "kronos" / "active_assets.json"
        if target.exists():
            return
        candidates = [
            resolved.resolved_data_dir / "kronos" / "active_assets.json",
            Path("data/research/intraday_opt_20261207_v1/kronos/active_assets.json"),
        ]
        for candidate in candidates:
            if candidate.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, target)
                return

    @classmethod
    def _run_research_run(cls, args: argparse.Namespace, *, settings: Settings | None = None) -> int:
        """在隔离研究目录下按冻结快照清单训练并登记通用底座。"""
        run_dir = Path(args.research_run).resolve()
        manifest_path = run_dir / "snapshot_manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"研究目录缺少冻结快照清单：{manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot_db = Path(manifest["snapshot_db"])
        if not snapshot_db.is_absolute():
            snapshot_db = (Path.cwd() / snapshot_db).resolve()
        if not snapshot_db.exists():
            raise ValueError(f"快照数据库不存在：{snapshot_db}")

        registry_db = run_dir / "base_models_registry.sqlite3"
        models_root = run_dir / "models"
        models_root.mkdir(parents=True, exist_ok=True)

        cutoffs_raw: list[tuple[str, str]] = []
        if args.cutoff:
            cutoffs_raw.append(("custom", args.cutoff))
        elif args.all_folds:
            for item in manifest.get("base_training_cutoffs", []):
                cutoffs_raw.append((str(item["label"]), str(item["cutoff_utc"])))
            if not cutoffs_raw and manifest.get("earliest_anchor_cutoff_utc"):
                cutoffs_raw.append(("pre_eval_anchor", str(manifest["earliest_anchor_cutoff_utc"])))
        if not cutoffs_raw:
            raise ValueError("快照清单未声明 base_training_cutoffs，且未通过 --cutoff 指定截止时间")

        train_products = list(manifest.get("base_training_products") or args.products)
        train_intervals = list(manifest.get("base_training_intervals") or ["day", "m60"])
        forecast_steps = int(manifest.get("base_forecast_steps") or max(args.forecast_steps, 24))
        kline_source = args.kline_source

        RuntimeBootstrap.prepare_native_runtime()
        base_settings = settings or Settings(
            data_dir=str(run_dir),
            timesfm_enabled="timesfm" in args.families,
            kronos_enabled="kronos" in args.families,
            news_enabled=False,
            live_quotes_enabled=False,
            market_bars_enabled=False,
            jd_holdings_sync_enabled=False,
            news_sync_enabled=False,
        )
        cls._ensure_isolated_kronos_assets(
            run_dir,
            settings or Settings(news_enabled=False, live_quotes_enabled=False, market_bars_enabled=False),
        )

        reports_by_label: dict[str, dict[str, object]] = {}
        with redirect_stdout(sys.stderr):
            trainer = cls._build_trainer(
                base_settings,
                source_db_path=snapshot_db,
                registry_db_path=registry_db,
                models_root=models_root,
            )
            for label, cutoff_str in cutoffs_raw:
                request = UniversalBaseTrainRequest(
                    products=train_products,
                    intervals=train_intervals,  # type: ignore[arg-type]
                    kline_source=kline_source,
                    data_cutoff_at=datetime.fromisoformat(cutoff_str),
                    families=args.families,
                    forecast_steps=forecast_steps,
                    timesfm_context_length=args.timesfm_context,
                    kronos_context_length=args.kronos_context,
                    max_samples_per_series=args.max_samples_per_series,
                    high_freq_stride=args.high_freq_stride,
                    epochs=args.epochs,
                    learning_rate=args.lr,
                    batch_size=args.batch_size,
                    lora_rank=args.lora_rank,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    seed=args.seed,
                )
                report = trainer.train_and_register(request)
                reports_by_label[label] = report.model_dump(mode="json")

        summary = {
            "research_run": str(run_dir),
            "snapshot_id": manifest.get("snapshot_id"),
            "snapshot_db": str(snapshot_db),
            "registry_db": str(registry_db),
            "models_root": str(models_root),
            "families": list(args.families),
            "forecast_steps": forecast_steps,
            "intervals": train_intervals,
            "products": train_products,
            "seed": args.seed,
            "runs": reports_by_label,
        }
        out_path = run_dir / "base_models_training.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """构建通用底座 LoRA 训练命令行参数解析器。"""
        parser = _UniversalBaseArgumentParser(
            prog="quant-agentic-train-universal-base",
            description="离线微调并登记 TimesFM / Kronos LoRA 通用底座（instrument_id=ALL）",
        )
        parser.add_argument(
            "--cutoff",
            required=False,
            default=None,
            help="训练样本可用时间硬上限（ISO8601 且须携带时区，如 2026-06-01T00:00:00+00:00）",
        )
        parser.add_argument(
            "--research-run",
            default=None,
            help="隔离研究运行目录（读取其中的 snapshot_manifest.json，并将权重与注册表写入该隔离目录）",
        )
        parser.add_argument(
            "--all-folds",
            action="store_true",
            default=False,
            help="配合 --research-run 按快照清单中的逐折/锚点截止时间完成全盘通用底座训练",
        )
        parser.add_argument(
            "--products",
            nargs="+",
            default=["WG-XAUUSD", "SGE-Au99.99", "CMBC-JCJ"],
            help="参与混合训练的品种编码列表",
        )
        parser.add_argument(
            "--intervals",
            nargs="+",
            choices=["day", "m60", "m15"],
            default=["day", "m60", "m15"],
            help="参与混合训练的周期列表",
        )
        parser.add_argument(
            "--kline-source",
            default=None,
            help="锁定单一 K 线来源（指定后严格校验 available_at 并记录序列血缘）",
        )
        parser.add_argument(
            "--families",
            nargs="+",
            choices=["timesfm", "kronos"],
            default=["timesfm", "kronos"],
            help="要训练的底座家族（默认同时训练 timesfm 与 kronos）",
        )
        parser.add_argument("--forecast-steps", type=int, default=5, help="预测步数（默认 5）")
        parser.add_argument("--timesfm-context", type=int, default=128, help="TimesFM 上下文长度（默认 128）")
        parser.add_argument("--kronos-context", type=int, default=128, help="Kronos 上下文长度（默认 128）")
        parser.add_argument("--max-samples-per-series", type=int, default=256, help="单序列最大采样配额（默认 256）")
        parser.add_argument("--high-freq-stride", type=int, default=4, help="m15/m60 去重叠步长（默认 4）")
        parser.add_argument("--epochs", type=int, default=3, help="LoRA 微调轮数（默认 3）")
        parser.add_argument("--lr", type=float, default=1e-4, help="学习率（默认 1e-4）")
        parser.add_argument("--batch-size", type=int, default=4, help="批大小（默认 4）")
        parser.add_argument("--lora-rank", type=int, default=16, help="LoRA 秩（默认 16）")
        parser.add_argument("--lora-alpha", type=float, default=32.0, help="LoRA alpha（默认 32.0）")
        parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout（默认 0.05）")
        parser.add_argument("--seed", type=int, default=42, help="固定随机种子（默认 42）")
        return parser

    @classmethod
    def run(cls, argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
        """执行通用底座 LoRA 训练并将结果以 JSON 输出。"""
        args = cls.build_parser().parse_args(list(argv) if argv is not None else None)
        try:
            if args.research_run:
                return cls._run_research_run(args, settings=settings)
            if not args.cutoff:
                raise ValueError("未指定 --research-run 时必须提供 --cutoff")
            cutoff = datetime.fromisoformat(args.cutoff)
            request = UniversalBaseTrainRequest(
                products=args.products,
                intervals=args.intervals,
                kline_source=args.kline_source,
                data_cutoff_at=cutoff,
                families=args.families,
                forecast_steps=args.forecast_steps,
                timesfm_context_length=args.timesfm_context,
                kronos_context_length=args.kronos_context,
                max_samples_per_series=args.max_samples_per_series,
                high_freq_stride=args.high_freq_stride,
                epochs=args.epochs,
                learning_rate=args.lr,
                batch_size=args.batch_size,
                lora_rank=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                seed=args.seed,
            )
            RuntimeBootstrap.prepare_native_runtime()
            resolved = settings or Settings(
                timesfm_enabled="timesfm" in request.families,
                kronos_enabled="kronos" in request.families,
                news_enabled=False,
                live_quotes_enabled=False,
                market_bars_enabled=False,
                jd_holdings_sync_enabled=False,
                news_sync_enabled=False,
            )
            # 上游模型加载与训练提示写入标准错误，确保标准输出仅包含 JSON 报告
            with redirect_stdout(sys.stderr):
                trainer = cls._build_trainer(resolved)
                report = trainer.train_and_register(request)
            print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
            return 0
        except (ValueError, ValidationError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        except Exception as exc:
            logger.exception("通用底座 LoRA 训练执行失败")
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        """进程主入口。"""
        raise SystemExit(cls.run(argv))


if __name__ == "__main__":
    UniversalBaseTrainCommand.main()
