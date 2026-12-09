"""Kronos 多周期 K 线本地推理、收益校准、微调与主流程 NetReturnModelProtocol 适配器。"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import sys
from collections import OrderedDict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Any, ClassVar

import numpy as np

from src.agents._lora import LoRAAdapter
from src.clients.kronos_assets import KronosAssetsClient
from src.commons.logging import LogManager
from src.contracts.domains.feature import FeatureSet, KronosPathStats, ModelPrediction
from src.contracts.domains.kronos import (
    KronosActiveAssets,
    KronosFinetuneSummary,
    KronosFreq,
    KronosPredictedBar,
)
from src.contracts.domains.market_bar import KLineBar
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import KronosDatasetError, KronosTrainingError

logger = LogManager.get_logger(__name__)

KLineLoader = Callable[[str, KronosFreq, datetime, int], list[KLineBar]]
AssetsResolver = Callable[[], KronosActiveAssets | None]


@LogManager.trace_class
class KronosAgent:
    """统一管理 Kronos 本地模型生命周期、多周期 K 线预测、主干微调与主流程净收益预测。"""

    _VERSION: ClassVar[str] = "kronos_v2"
    _LOCK: ClassVar[RLock] = RLock()
    _MAX_CACHE_SIZE: ClassVar[int] = 256
    _DEFAULT_LORA_TARGETS: ClassVar[tuple[str, ...]] = ("q_proj", "k_proj", "v_proj", "out_proj")
    _FREQ_DELTA: ClassVar[dict[KronosFreq, timedelta]] = {
        "m5": timedelta(minutes=5),
        "m15": timedelta(minutes=15),
        "m30": timedelta(minutes=30),
        "m60": timedelta(hours=1),
        "4h": timedelta(hours=4),
        "day": timedelta(days=1),
        "week": timedelta(weeks=1),
    }

    MANIFEST_NAME: ClassVar[str] = "manifest.json"
    CHECKSUM_NAME: ClassVar[str] = "export_checksum.json"

    def __init__(
        self,
        *,
        is_enabled: bool = True,
        source: str | Path | None = None,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        device: str = "auto",
        context_length: int = 512,
        model_dir: str | Path | None = None,
        manifest: dict[str, Any] | None = None,
        kline_loader: KLineLoader | None = None,
        assets_resolver: AssetsResolver | None = None,
    ) -> None:
        self._enabled = is_enabled
        self._source = Path(source) if source is not None else None
        self._model_path = Path(model_path) if model_path is not None else None
        self._tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
        self._device = device
        self._context_length = max(16, min(int(context_length), 512))
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._manifest = manifest
        self._kline_loader = kline_loader
        self._assets_resolver = assets_resolver
        self._torch: Any = None
        self._predictor: Any = None
        self._time_features: Any = None
        self._resolved_device: str | None = None
        self._cache_lock: RLock = RLock()
        self._prediction_cache: OrderedDict[tuple[int, str], ModelPrediction] = OrderedDict()

    @staticmethod
    def _resolve_device(device: str, torch_mod: Any) -> str:
        """解析运行设备，支持 auto 自动选择 cuda / mps / cpu。"""
        if device != "auto":
            return device
        if torch_mod.cuda.is_available():
            return "cuda"
        mps = getattr(torch_mod.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def _load_source(cls, source: Path) -> ModuleType:
        """按完整校验和加载上游 Kronos 源码包。"""
        KronosAssetsClient.verify_source(source)
        package = sys.modules.get("model")
        path = source / "model" / "__init__.py"
        if package is not None:
            if Path(str(package.__file__)).resolve() != path.resolve():
                raise KronosTrainingError("进程中已加载其他 model 包")
            return package
        spec = importlib.util.spec_from_file_location("model", path)
        if spec is None or spec.loader is None:
            raise KronosTrainingError("无法加载 Kronos 上游模块")
        package = importlib.util.module_from_spec(spec)
        sys.modules["model"] = package
        try:
            spec.loader.exec_module(package)
        except BaseException:
            for name in tuple(sys.modules):
                if name == "model" or name.startswith("model."):
                    sys.modules.pop(name, None)
            raise
        return package

    def _refresh_missing_assets(self) -> None:
        """按需通过资产回调补全尚未配置的源码、主干权重与分词器路径。"""
        if self._assets_resolver is None:
            return
        if self._source is not None and self._model_path is not None and self._tokenizer_path is not None:
            return
        assets = self._assets_resolver()
        if assets is None:
            return
        if self._source is None and assets.source:
            self._source = Path(assets.source)
        if self._model_path is None and assets.model:
            self._model_path = Path(assets.model)
        if self._tokenizer_path is None and assets.tokenizer:
            self._tokenizer_path = Path(assets.tokenizer)

    def _load(self) -> None:
        """延迟加载 torch、上游 KronosPredictor、主干权重与冻结分词器。"""
        if self._predictor is not None:
            return
        with self._LOCK:
            if self._predictor is not None:
                return
            if not self._enabled:
                raise KronosTrainingError("Kronos 推理未启用")
            self._refresh_missing_assets()
            if self._source is None or self._model_path is None or self._tokenizer_path is None:
                raise KronosTrainingError("Kronos 上游源码或权重路径未配置，请先执行 bootstrap")
            try:
                import torch
            except ImportError as exc:
                raise KronosTrainingError("未安装 Kronos 运行依赖 torch，请使用 --extra kronos 安装") from exc
            for checkpoint in (self._model_path, self._tokenizer_path):
                if not (checkpoint / "model.safetensors").is_file() or not (checkpoint / "config.json").is_file():
                    raise KronosDatasetError("Kronos 检查点需要 config.json 和 model.safetensors")
            resolved_device = self._resolve_device(self._device, torch)
            upstream = self._load_source(self._source)
            predictor = upstream.KronosPredictor(
                upstream.Kronos.from_pretrained(str(self._model_path), local_files_only=True),
                upstream.KronosTokenizer.from_pretrained(str(self._tokenizer_path), local_files_only=True),
                device=resolved_device,
                max_context=self._context_length,
            )
            predictor.model.eval()
            predictor.tokenizer.eval()
            predictor.tokenizer.requires_grad_(False)
            self._torch = torch
            self._time_features = importlib.import_module("model.kronos").calc_time_stamps
            self._resolved_device = resolved_device
            self._predictor = predictor

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """将时间戳统一规整为 UTC 时区感知时间，朴素时间按 UTC 解释。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _normalize_bar(
        bar_time: datetime,
        raw_open: float,
        raw_high: float,
        raw_low: float,
        raw_close: float,
        raw_vol: float,
    ) -> KronosPredictedBar:
        """规整单根预测 K 线，确保 OHLC 顺序合法且数值有限。"""
        if not math.isfinite(raw_close) or raw_close <= 0:
            raise KronosTrainingError("Kronos 返回无效预测收盘价")
        open_price = raw_open if math.isfinite(raw_open) and raw_open > 0 else raw_close
        high_price = max(raw_high if math.isfinite(raw_high) and raw_high > 0 else raw_close, open_price, raw_close)
        low_price = min(raw_low if math.isfinite(raw_low) and raw_low > 0 else raw_close, open_price, raw_close)
        volume = raw_vol if math.isfinite(raw_vol) and raw_vol >= 0 else 0.0
        aware_time = KronosAgent._to_utc(bar_time)
        return KronosPredictedBar(
            bar_time=aware_time,
            open_price=round(float(open_price), 4),
            high_price=round(float(high_price), 4),
            low_price=round(float(low_price), 4),
            close_price=round(float(raw_close), 4),
            volume=round(float(volume), 4),
        )

    @staticmethod
    def sha256_file(path: Path) -> str:
        """计算单个文件的 SHA-256 十六进制摘要。"""
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    @classmethod
    def load_manifest(cls, path: Path, *, exported: bool = False) -> dict[str, Any]:
        """加载并核验 Kronos 模型包中的文件内容与 SHA-256 摘要。"""
        checksum = path / cls.CHECKSUM_NAME
        if exported or checksum.is_file():
            if not checksum.is_file():
                raise ValueError(f"Kronos 产物缺失：{checksum.name}")
            files = json.loads(checksum.read_text(encoding="utf-8"))
            actual = {str(file.relative_to(path)) for file in path.rglob("*") if file.is_file() and file != checksum}
            if actual != set(files) or cls.MANIFEST_NAME not in actual:
                raise ValueError("Kronos 模型包文件清单不一致")
            for name, value in files.items():
                if cls.sha256_file(path / name) != value:
                    raise ValueError(f"Kronos 模型校验失败：{name}")
        manifest_path = path / cls.MANIFEST_NAME
        if not manifest_path.is_file():
            raise ValueError(f"Kronos 产物缺失：{manifest_path.name}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def resolve_artifact_assets(path: Path, manifest: dict[str, Any]) -> tuple[dict[str, Any], Path | None]:
        """解析模型包内的预训练权重、分词器与可选微调检查点路径。"""
        checkpoint = manifest.get("checkpoint")
        if checkpoint not in (None, "checkpoint"):
            raise ValueError("Kronos 模型检查点路径无效")
        if path.joinpath("pretrained").is_dir():
            assets = {**manifest["assets"], "model": str(path / "pretrained"), "tokenizer": str(path / "tokenizer")}
        else:
            assets = manifest["assets"]
        return assets, (path / checkpoint if checkpoint else None)

    @classmethod
    def build_future_timestamps(cls, last_time: datetime, freq: KronosFreq, steps: int) -> list[datetime]:
        """按周期生成未来 steps 根 K 线时间戳（自动跳过周末休市日）。"""
        delta = cls._FREQ_DELTA[freq]
        cursor = cls._to_utc(last_time)
        result: list[datetime] = []
        while len(result) < steps:
            cursor = cursor + delta
            if freq != "week" and cursor.weekday() >= 5:
                continue
            result.append(cursor)
        return result

    @property
    def model_dir(self) -> Path | None:
        """返回当前模型产物目录。"""
        return self._model_dir

    @property
    def manifest(self) -> dict[str, Any]:
        """返回已加载的模型清单。"""
        return self._manifest or {}

    @property
    def context_length(self) -> int:
        """返回模型上下文长度上限。"""
        return self._context_length

    @property
    def horizons(self) -> list[HoldingPeriod]:
        """返回产物中已校准的持有期列表。"""
        raw = self.manifest.get("horizons")
        if not isinstance(raw, dict):
            return []
        return [HoldingPeriod(key) for key in raw]

    @property
    def calibrated_until(self) -> datetime:
        """返回模型校准结束时刻（UTC）。"""
        raw = self.manifest.get("calibrated_until")
        if not isinstance(raw, str) or not raw:
            raise KronosDatasetError("Kronos 产物缺少 calibrated_until 字段")
        parsed = datetime.fromisoformat(raw)
        return self._to_utc(parsed)

    @property
    def checkpoint_dir(self) -> Path | None:
        """返回微调检查点目录（未微调返回 None）。"""
        if self._model_dir is None:
            return None
        checkpoint = self.manifest.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint:
            return None
        candidate = self._model_dir / checkpoint
        return candidate if candidate.is_dir() else None

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        source: str | Path | None = None,
        device: str = "auto",
        exported: bool = False,
        use_baseline: bool = False,
        kline_loader: KLineLoader | None = None,
    ) -> KronosAgent:
        """从暂存或已导出模型目录加载并校验 Kronos 模型实例。"""
        directory = Path(model_dir)
        manifest = cls.load_manifest(directory, exported=exported)
        assets, checkpoint_path = cls.resolve_artifact_assets(directory, manifest)
        model_path = Path(assets["model"]) if use_baseline or checkpoint_path is None else checkpoint_path
        resolved_source = (
            Path(source)
            if source is not None
            else (Path(assets["source"]) if isinstance(assets.get("source"), str) else None)
        )
        return cls(
            is_enabled=True,
            source=resolved_source,
            model_path=model_path,
            tokenizer_path=Path(assets["tokenizer"]),
            device=device,
            context_length=int(manifest.get("context_length", 512)),
            model_dir=directory,
            manifest=manifest,
            kline_loader=kline_loader,
        )

    @classmethod
    def fit_calibration_entry(
        cls,
        *,
        predicted_returns: np.ndarray,
        actual_returns: np.ndarray,
        confidence_level: float,
        steps: int,
        trained_until: datetime,
        calibrated_until: datetime,
    ) -> dict[str, Any]:
        """按持有期拟合线性收益校准与 Conformal 置信下界残差分位。"""
        pred = np.asarray(predicted_returns, dtype=np.float64)
        actual = np.asarray(actual_returns, dtype=np.float64)
        mask = np.isfinite(pred) & np.isfinite(actual)
        pred, actual = pred[mask], actual[mask]
        if len(pred) < 2:
            raise KronosDatasetError("校准样本数不足，无法拟合 Kronos 收益校准参数")
        variance = float(np.var(pred))
        if math.isfinite(variance) and variance > 1e-18:
            covariance = float(np.mean((pred - pred.mean()) * (actual - actual.mean())))
            coefficient = float(np.clip(covariance / variance, -5.0, 5.0))
            intercept = float(actual.mean() - coefficient * pred.mean())
        else:
            coefficient = 0.0
            intercept = float(actual.mean())
        calibrated = intercept + coefficient * pred
        residuals = actual - calibrated
        alpha = max(1e-3, min(0.5, 1.0 - confidence_level))
        conformal_q = float(np.quantile(residuals, alpha))
        residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 1e-4
        return {
            "steps": int(steps),
            "sample_count": int(len(pred)),
            "intercept": intercept,
            "coefficient": coefficient,
            "conformal_q": conformal_q,
            "residual_std": max(residual_std, 1e-6),
            "residuals": [float(v) for v in residuals.tolist()],
            "confidence_level": float(confidence_level),
            "trained_until": cls._to_utc(trained_until).isoformat(),
            "calibrated_until": cls._to_utc(calibrated_until).isoformat(),
        }

    @classmethod
    def save_artifact(cls, output_dir: str | Path, *, manifest: dict[str, Any]) -> Path:
        """将模型清单写入目标目录。"""
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / cls.MANIFEST_NAME
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return path

    def is_available(self) -> bool:
        """判断 Kronos 运行依赖与本地权重资产是否已就绪。"""
        if not self._enabled:
            return False
        if self._predictor is not None:
            return True
        with self._LOCK:
            self._refresh_missing_assets()
            source = self._source
            model_path = self._model_path
            tokenizer_path = self._tokenizer_path
        if source is None or model_path is None or tokenizer_path is None:
            return False
        return (model_path / "model.safetensors").is_file() and (tokenizer_path / "model.safetensors").is_file()

    def clone_isolated(
        self,
        *,
        source: str | Path | None = None,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        manifest: dict[str, Any] | None = None,
        kline_loader: KLineLoader | None = None,
        freeze_assets: bool = False,
    ) -> KronosAgent:
        """构造与线上单例完全隔离的离线实例，避免训练或回测污染全局状态。"""
        if freeze_assets:
            if source is None or model_path is None or tokenizer_path is None:
                raise ValueError("冻结 Kronos 实例必须显式绑定 source、model_path 与 tokenizer_path，禁止继承活动资产")
            resolved_source: str | Path | None = source
            resolved_model: str | Path | None = model_path
            resolved_tokenizer: str | Path | None = tokenizer_path
            resolver = None
        else:
            with self._LOCK:
                self._refresh_missing_assets()
                resolved_source = source if source is not None else self._source
                resolved_model = model_path if model_path is not None else self._model_path
                resolved_tokenizer = tokenizer_path if tokenizer_path is not None else self._tokenizer_path
            resolver = self._assets_resolver
        return KronosAgent(
            is_enabled=self._enabled,
            source=resolved_source,
            model_path=resolved_model,
            tokenizer_path=resolved_tokenizer,
            device=self._device,
            context_length=self._context_length,
            model_dir=self._model_dir,
            manifest=manifest if manifest is not None else self._manifest,
            kline_loader=kline_loader if kline_loader is not None else self._kline_loader,
            assets_resolver=resolver,
        )

    def cache_prediction(self, as_of: datetime, horizon: HoldingPeriod, prediction: ModelPrediction) -> None:
        """按决策时点与持有期写入预测缓存（供离线回测批量预计算复用）。"""
        key = (round(as_of.timestamp()), horizon.value)
        with self._cache_lock:
            self._prediction_cache[key] = prediction
            self._prediction_cache.move_to_end(key)
            while len(self._prediction_cache) > self._MAX_CACHE_SIZE:
                self._prediction_cache.popitem(last=False)

    def forecast_klines(
        self,
        values: list[list[float]],
        history: list[datetime],
        future: list[datetime],
        *,
        seed: int = 42,
        sample_count: int = 8,
    ) -> list[KronosPredictedBar]:
        """根据历史多周期 OHLCVA K 线序列预测未来多根完整 K 线。"""
        if not values or len(values) != len(history) or not future:
            raise KronosDatasetError("Kronos 预测输入序列为空或长度不匹配")
        self._load()
        import pandas as pd

        frame = pd.DataFrame(values, columns=["open", "high", "low", "close", "volume", "amount"])
        hist_series = pd.Series(pd.to_datetime([self._to_utc(dt).replace(tzinfo=None) for dt in history]))
        fut_series = pd.Series(pd.to_datetime([self._to_utc(dt).replace(tzinfo=None) for dt in future]))
        with self._LOCK, self._torch.inference_mode(), self._torch.random.fork_rng(devices=[]):
            self._torch.manual_seed(seed)
            result = self._predictor.predict(
                frame,
                hist_series,
                fut_series,
                pred_len=len(future),
                sample_count=sample_count,
                verbose=False,
            )
        bars: list[KronosPredictedBar] = []
        for idx, bar_time in enumerate(future):
            row_open = float(result["open"].iloc[idx]) if "open" in result else float(result["close"].iloc[idx])
            row_high = float(result["high"].iloc[idx]) if "high" in result else float(result["close"].iloc[idx])
            row_low = float(result["low"].iloc[idx]) if "low" in result else float(result["close"].iloc[idx])
            row_close = float(result["close"].iloc[idx])
            row_vol = float(result["volume"].iloc[idx]) if "volume" in result else 0.0
            bars.append(self._normalize_bar(bar_time, row_open, row_high, row_low, row_close, row_vol))
        return bars

    def forecast_return(
        self,
        values: list[list[float]],
        history: list[datetime],
        future: list[datetime],
        *,
        seed: int = 42,
        sample_count: int = 8,
    ) -> tuple[float, list[KronosPredictedBar]]:
        """预测未来多根 K 线并返回终点相对最新历史收盘价的收益率。"""
        bars = self.forecast_klines(values, history, future, seed=seed, sample_count=sample_count)
        last_close = float(values[-1][3])
        if not math.isfinite(last_close) or last_close <= 0:
            raise KronosDatasetError("最新历史收盘价无效")
        raw_return = bars[-1].close_price / last_close - 1.0
        return raw_return, bars

    @staticmethod
    def compute_path_stats_from_bars(
        last_close: float,
        paths: Sequence[Sequence[KronosPredictedBar]],
        *,
        tp_pct: float = 0.005,
        sl_pct: float = 0.005,
    ) -> KronosPathStats:
        """从多条独立预测 K 线路径汇总收益分布、MFE/MAE、波幅与双障碍先止盈概率。"""
        if not math.isfinite(last_close) or last_close <= 0.0:
            raise KronosDatasetError("最新历史收盘价无效，无法计算路径统计")
        if not paths:
            raise KronosDatasetError("独立预测路径列表为空")
        end_returns: list[float] = []
        mfes: list[float] = []
        maes: list[float] = []
        ranges: list[float] = []
        tp_hits = 0
        for path in paths:
            if not path:
                continue
            highs = [max(bar.high_price, bar.open_price, bar.close_price) for bar in path]
            lows = [min(bar.low_price, bar.open_price, bar.close_price) for bar in path]
            end_ret = path[-1].close_price / last_close - 1.0
            mfe = max(highs) / last_close - 1.0
            mae = min(lows) / last_close - 1.0
            range_pct = max(0.0, (max(highs) - min(lows)) / last_close)
            end_returns.append(end_ret)
            mfes.append(mfe)
            maes.append(mae)
            ranges.append(range_pct)
            # 同 K 线双障碍触发采用保守规则（先视作止损触发，不计入止盈）
            for bar in path:
                hit_tp = (bar.high_price / last_close - 1.0) >= tp_pct
                hit_sl = (bar.low_price / last_close - 1.0) <= -sl_pct
                if hit_sl:
                    break
                if hit_tp:
                    tp_hits += 1
                    break
        if not end_returns:
            raise KronosDatasetError("没有有效的预测 K 线路径")
        arr = np.asarray(end_returns, dtype=np.float64)
        return KronosPathStats(
            ret_mean=round(float(np.mean(arr)), 6),
            ret_std=round(float(np.std(arr)), 6),
            mfe=round(float(np.mean(mfes)), 6),
            mae=round(float(np.mean(maes)), 6),
            range_pct=round(float(np.mean(ranges)), 6),
            up_barrier_prob=round(tp_hits / len(end_returns), 4),
            sample_count=len(end_returns),
        )

    def extract_path_stats(
        self,
        values: list[list[float]],
        history: list[datetime],
        future: list[datetime],
        *,
        sample_count: int = 12,
        seed: int = 42,
        tp_pct: float = 0.005,
        sl_pct: float = 0.005,
    ) -> KronosPathStats:
        """执行多条独立路径自回归采样并聚合为融合层可用的路径风险统计特征。"""
        last_close = float(values[-1][3])
        paths: list[list[KronosPredictedBar]] = []
        for idx in range(max(1, sample_count)):
            bars = self.forecast_klines(values, history, future, seed=seed + idx, sample_count=1)
            paths.append(bars)
        return self.compute_path_stats_from_bars(last_close, paths, tp_pct=tp_pct, sl_pct=sl_pct)

    def calibrate_return(
        self,
        raw_return: float,
        horizon: HoldingPeriod,
        *,
        entry: dict[str, Any] | None = None,
    ) -> ModelPrediction:
        """将 Kronos 原始预测收益率映射为经过校准的标准 ModelPrediction。"""
        resolved = entry
        if resolved is None:
            horizons = self.manifest.get("horizons")
            if isinstance(horizons, dict) and isinstance(horizons.get(horizon.value), dict):
                resolved = horizons[horizon.value]
        if not isinstance(resolved, dict):
            raise KronosDatasetError(f"Kronos 产物缺少 {horizon.value} 持有期校准参数")
        expected = float(resolved["intercept"]) + float(resolved["coefficient"]) * float(raw_return)
        lcb = expected + float(resolved["conformal_q"])
        residuals = resolved.get("residuals")
        if isinstance(residuals, list) and residuals:
            win_prob = float(np.mean(np.asarray(residuals, dtype=np.float64) + expected > 0.0))
        else:
            std = max(float(resolved.get("residual_std", 1e-4)), 1e-6)
            win_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, expected / std))))
        version = str(self.manifest.get("run_id") or self._VERSION)
        return ModelPrediction(
            model_version=version,
            is_calibrated=True,
            horizon=horizon,
            expected_net_return=round(expected, 6),
            net_return_lcb=round(lcb, 6),
            win_probability=round(max(0.0, min(1.0, win_prob)), 4),
            uncertainty=round(max(float(resolved.get("residual_std", 1e-4)), 1e-6), 6),
            feature_importance={"kronos_kline_path": 1.0},
        )

    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        """实现主流程 NetReturnModelProtocol：按 features.as_of 拉取 PIT 多周期 K 线并输出净收益预测。"""
        cache_key = (round(features.as_of.timestamp()), horizon.value)
        with self._cache_lock:
            cached = self._prediction_cache.get(cache_key)
            if cached is not None:
                self._prediction_cache.move_to_end(cache_key)
                return cached
        horizons = self.manifest.get("horizons")
        if not isinstance(horizons, dict) or horizon.value not in horizons:
            raise KronosDatasetError(f"Kronos 模型未训练 {horizon.value} 持有期")
        if self._kline_loader is None:
            raise KronosTrainingError("Kronos 线上预测缺少 K 线数据加载器")
        entry = horizons[horizon.value]
        product_code = str(self.manifest["product_code"])
        freq: KronosFreq = self.manifest["freq"]
        context_length = int(self.manifest.get("context_length", self._context_length))
        steps = int(entry["steps"])
        bars = self._kline_loader(product_code, freq, features.as_of, context_length)
        if len(bars) < min(16, context_length):
            raise KronosDatasetError(f"历史 K 线不足（{len(bars)} 根），无法执行 Kronos 推理")
        window = bars[-context_length:]
        values = [
            [
                float(bar.open_price),
                float(bar.high_price),
                float(bar.low_price),
                float(bar.close_price),
                float(bar.volume or 0.0),
                float(bar.turnover or 0.0),
            ]
            for bar in window
        ]
        history = [bar.bar_time for bar in window]
        future = self.build_future_timestamps(history[-1], freq, steps)
        raw_return, _ = self.forecast_return(
            values,
            history,
            future,
            seed=int(self.manifest.get("seed", 42)),
            sample_count=int(self.manifest.get("sample_count", 8)),
        )
        prediction = self.calibrate_return(raw_return, horizon, entry=entry)
        self.cache_prediction(features.as_of, horizon, prediction)
        return prediction

    def get_model_info(self) -> dict[str, Any]:
        """返回与 TimesFMMultiFactorAgent / QlibAgent 对齐的模型元信息。"""
        manifest = self._manifest or {}
        horizons = list(manifest.get("horizons", {}).keys()) if isinstance(manifest.get("horizons"), dict) else []
        return {
            "model_version": self._VERSION,
            "run_id": manifest.get("run_id"),
            "backend": "kronos",
            "enabled": self._enabled,
            "available": self.is_available(),
            "device": self._resolved_device or self._device,
            "context_length": self._context_length,
            "product_code": manifest.get("product_code"),
            "freq": manifest.get("freq"),
            "horizons": horizons,
            "calibrated_until": manifest.get("calibrated_until"),
            "model_dir": str(self._model_dir) if self._model_dir is not None else None,
            "production_approved": False,
        }

    def finetune(
        self,
        train: list[tuple[list[list[float]], list[datetime]]],
        validation: list[tuple[list[list[float]], list[datetime]]],
        *,
        output: Path,
        pred_steps: int,
        epochs: int,
        lr: float = 1e-4,
        batch_size: int = 4,
        weight_decay: float = 0.01,
        grad_clip: float = 3.0,
        seed: int = 42,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        lora_target_modules: Sequence[str] | None = None,
    ) -> KronosFinetuneSummary:
        """冻结分词器微调主干权重（可选 LoRA 低秩适配），按验证集损失保留最佳检查点。"""
        if not train or not validation:
            raise KronosDatasetError("Kronos 微调训练集或验证集为空")
        logger.info(
            "开始微调 Kronos 主干 train=%d val=%d pred_steps=%d epochs=%d use_lora=%s output=%s",
            len(train),
            len(validation),
            pred_steps,
            epochs,
            use_lora,
            output,
        )
        if pred_steps <= 0:
            raise KronosDatasetError(f"Kronos 微调预测步数必须大于 0，当前为 {pred_steps}")
        if batch_size <= 0 or not math.isfinite(weight_decay) or weight_decay < 0.0:
            raise KronosTrainingError("Kronos 微调批大小或权重衰减参数无效")
        if not math.isfinite(grad_clip) or grad_clip <= 0.0:
            raise KronosTrainingError("Kronos 微调梯度裁剪阈值必须为有限正数")
        if use_lora:
            if lora_rank <= 0:
                raise KronosTrainingError("LoRA 秩（rank）必须为正整数")
            if not math.isfinite(lora_alpha) or lora_alpha <= 0.0:
                raise KronosTrainingError("LoRA 缩放系数（alpha）必须为有限正数")
            if not math.isfinite(lora_dropout) or not 0.0 <= lora_dropout < 1.0:
                raise KronosTrainingError("LoRA Dropout 必须在 [0, 1) 范围内")
        for split_name, split_samples in (("训练集", train), ("验证集", validation)):
            for values, timestamps in split_samples:
                if len(values) <= pred_steps or len(timestamps) <= pred_steps:
                    raise KronosDatasetError(f"Kronos 微调{split_name}样本长度必须大于预测步数 {pred_steps}")
        self._load()
        import pandas as pd

        torch = self._torch
        model = self._predictor.model
        tokenizer = self._predictor.tokenizer
        adapter: LoRAAdapter | None = None
        best_loss = float("inf")
        rng = np.random.default_rng(seed)
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                if use_lora:
                    for param in model.parameters():
                        if hasattr(param, "requires_grad_"):
                            param.requires_grad_(False)
                    try:
                        adapter = LoRAAdapter.apply(
                            [model],
                            torch_mod=torch,
                            target_names=lora_target_modules or self._DEFAULT_LORA_TARGETS,
                            rank=lora_rank,
                            alpha=lora_alpha,
                            dropout=lora_dropout,
                        )
                    except ValueError as exc:
                        raise KronosTrainingError(f"Kronos LoRA 配置无效：{exc}") from exc
                    if adapter.adapted_count == 0:
                        raise KronosTrainingError("未匹配到可注入 LoRA 的目标线性层，请检查 lora_target_modules 配置")

                all_params_list = list(model.parameters())
                total_param_count = sum(int(p.numel()) for p in all_params_list if hasattr(p, "numel"))
                trainable_list = adapter.lora_parameters() if adapter is not None else all_params_list
                trainable_param_count = sum(
                    int(p.numel()) for p in trainable_list if hasattr(p, "numel") and getattr(p, "requires_grad", True)
                )
                adapted_layers = adapter.adapted_count if adapter is not None else 0

                optimizer = torch.optim.AdamW(
                    trainable_list,
                    lr=lr,
                    weight_decay=weight_decay,
                )
                for _ in range(epochs):
                    for training, samples in ((True, train), (False, validation)):
                        model.train(training)
                        losses: list[float] = []
                        order = rng.permutation(len(samples)) if training else range(len(samples))
                        for offset in range(0, len(samples), batch_size):
                            batch = [samples[int(index)] for index in order[offset : offset + batch_size]]
                            values = np.asarray([row[0] for row in batch], dtype=np.float32)
                            history = values[:, :-pred_steps, :]
                            centered = np.clip(
                                (values - history.mean(axis=1, keepdims=True))
                                / (history.std(axis=1, keepdims=True) + 1e-5),
                                -5,
                                5,
                            )
                            device = self._predictor.device
                            tensor = torch.as_tensor(centered, device=device)
                            stamps = torch.as_tensor(
                                np.asarray(
                                    [
                                        self._time_features(
                                            pd.Series(
                                                pd.to_datetime([self._to_utc(dt).replace(tzinfo=None) for dt in row[1]])
                                            )
                                        ).to_numpy()
                                        for row in batch
                                    ]
                                ),
                                device=device,
                                dtype=torch.float32,
                            )
                            with torch.no_grad():
                                coarse, fine = tokenizer.encode(tensor, half=True)
                            with torch.set_grad_enabled(training):
                                loss, _, _ = model.head.compute_loss(
                                    *model(coarse[:, :-1], fine[:, :-1], stamps[:, :-1, :]),
                                    coarse[:, 1:],
                                    fine[:, 1:],
                                )
                                if training:
                                    optimizer.zero_grad()
                                    loss.backward()
                                    torch.nn.utils.clip_grad_norm_(
                                        trainable_list,
                                        grad_clip,
                                    )
                                    optimizer.step()
                                losses.append(float(loss.detach().cpu()))
                        if not training and losses and float(np.mean(losses)) < best_loss:
                            best_loss = float(np.mean(losses))
                            output.mkdir(parents=True, exist_ok=True)
                            if adapter is not None:
                                with adapter.merged_for_save():
                                    model.save_pretrained(str(output))
                            else:
                                model.save_pretrained(str(output))
        finally:
            if adapter is not None:
                adapter.restore(merge=False)
            if use_lora:
                for param in model.parameters():
                    if hasattr(param, "requires_grad_"):
                        param.requires_grad_(True)
            model.eval()
        return KronosFinetuneSummary(
            enabled=True,
            use_lora=use_lora,
            lora_rank=lora_rank if use_lora else None,
            lora_alpha=lora_alpha if use_lora else None,
            lora_adapted_layers=adapted_layers,
            trainable_params=trainable_param_count,
            total_params=total_param_count,
            epochs=epochs,
            learning_rate=lr,
            sample_count=len(train),
            best_val_loss=round(best_loss, 6) if math.isfinite(best_loss) else None,
            checkpoint_saved=output.is_dir() and (output / "model.safetensors").is_file(),
        )
