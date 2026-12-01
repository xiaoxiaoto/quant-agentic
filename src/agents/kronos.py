"""固定上游版本的 Kronos 本地模型加载、推理、校准映射及冻结分词器的主干微调。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Any, ClassVar

import numpy as np

from src.clients.kronos_assets import KronosAssetsClient
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.kronos import KronosCalibratedForecast
from src.contracts.enums.trading import HoldingPeriod


class KronosAgent:
    """将上游 K 线模型限定在显式准备的本地权重和代码版本。"""

    _VERSION: ClassVar[str] = "kronos_v1"
    _LOCK = RLock()

    def __init__(
        self,
        source: str | Path,
        model: str | Path,
        tokenizer: str | Path,
        *,
        device: str = "cpu",
        model_dir: str | Path | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        import torch

        source_path = Path(source)
        model_path = Path(model)
        tokenizer_path = Path(tokenizer)
        self._torch = torch
        self._source = source_path
        self._model_path = model_path
        self._tokenizer_path = tokenizer_path
        self._device = device
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._manifest = manifest
        for checkpoint in (model_path, tokenizer_path):
            if not (checkpoint / "model.safetensors").is_file() or not (checkpoint / "config.json").is_file():
                raise ValueError("Kronos 检查点需要 config.json 和 model.safetensors")
        with self._LOCK:
            upstream = self._load_source(source_path)
        self._predictor = upstream.KronosPredictor(
            upstream.Kronos.from_pretrained(str(model_path), local_files_only=True),
            upstream.KronosTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True),
            device=device,
            max_context=512,
        )
        self._predictor.model.eval()
        self._predictor.tokenizer.eval()
        self._predictor.tokenizer.requires_grad_(False)
        self._time_features = importlib.import_module("model.kronos").calc_time_stamps

    @classmethod
    def _load_source(cls, source: Path) -> ModuleType:
        KronosAssetsClient.verify_source(source)
        package = sys.modules.get("model")
        path = source / "model" / "__init__.py"
        if package is not None:
            if Path(str(package.__file__)).resolve() != path.resolve():
                raise RuntimeError("进程中已加载其他 model 包")
            return package
        spec = importlib.util.spec_from_file_location("model", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("无法加载 Kronos 上游模块")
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

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        source: str | Path,
        device: str = "cpu",
        exported: bool = False,
        use_baseline: bool = False,
    ) -> KronosAgent:
        """从暂存或已导出模型目录加载并校验 Kronos 模型实例。"""
        directory = Path(model_dir)
        manifest = KronosAssetsClient.load_manifest(directory, exported=exported)
        assets, checkpoint_path = KronosAssetsClient.resolve_artifact_assets(directory, manifest)
        model_path = Path(assets["model"]) if use_baseline or checkpoint_path is None else checkpoint_path
        return cls(
            source,
            model_path,
            Path(assets["tokenizer"]),
            device=device,
            model_dir=directory,
            manifest=manifest,
        )

    @staticmethod
    def calibrate_forecast(prices: list[float], fit: dict[str, Any], version: str) -> KronosCalibratedForecast | None:
        """把两步价格路径变换为强类型的预期净收益及盈利概率预测。"""
        if not fit.get("eligible"):
            return None
        expected = fit["intercept"] + fit["coefficient"] * (prices[1] / prices[0] - 1)
        prediction = ModelPrediction(
            model_version=version,
            is_calibrated=not fit["proxy"],
            horizon=HoldingPeriod.D1,
            expected_net_return=expected,
            net_return_lcb=expected + fit["q10"],
            win_probability=float(np.mean(np.asarray(fit["residuals"]) + expected > 0)),
            uncertainty=fit["residual_std"],
        )
        return KronosCalibratedForecast(
            prediction=prediction,
            close_forecast=list(prices),
            is_proxy=bool(fit["proxy"]),
        )

    def forecast(self, values: list[list[float]], history: list[str], future: list[str], seed: int) -> list[float]:
        """返回未来两个交易日的收盘预测。"""
        import pandas as pd

        frame = pd.DataFrame(values, columns=["open", "high", "low", "close", "volume", "amount"])
        with self._LOCK, self._torch.inference_mode(), self._torch.random.fork_rng(devices=[]):
            self._torch.manual_seed(seed)
            result = self._predictor.predict(
                frame,
                pd.Series(pd.to_datetime(history)),
                pd.Series(pd.to_datetime(future)),
                pred_len=len(future),
                sample_count=8,
                verbose=False,
            )
        prices = [float(value) for value in result["close"]]
        if not all(np.isfinite(price) and price > 0 for price in prices):
            raise ValueError("Kronos 返回无效预测价格")
        return prices

    def predict(
        self,
        values: list[list[float]],
        history: list[str],
        future: list[str],
        *,
        seed: int = 42,
        fit: dict[str, Any] | None = None,
        version: str | None = None,
        proxy: bool = False,
    ) -> ModelPrediction:
        """执行两步收盘预测并按校准参数输出标准净收益预测。"""
        resolved_fit = fit
        if resolved_fit is None:
            if self._manifest is None:
                raise ValueError("Kronos 推理缺少校准参数，请通过 from_model_dir 加载或显式传入 fit")
            resolved_fit = self._manifest.get("proxy_calibration" if proxy else "bank_calibration")
        if not isinstance(resolved_fit, dict):
            raise ValueError("Kronos 校准参数缺失或格式无效")
        resolved_version = version or (
            str(self._manifest["run_id"])
            if self._manifest is not None and self._manifest.get("run_id")
            else self._VERSION
        )
        prices = self.forecast(values, history, future, seed)
        calibrated = self.calibrate_forecast(prices, resolved_fit, resolved_version)
        if calibrated is None:
            raise ValueError("Kronos 校准参数未达门槛，无法输出有效净收益预测")
        return calibrated.prediction

    def get_model_info(self) -> dict[str, Any]:
        """返回 Kronos 模型版本、路径、设备及校准元信息。"""
        manifest = self._manifest or {}
        return {
            "model_version": self._VERSION,
            "run_id": manifest.get("run_id"),
            "upstream": manifest.get("upstream", KronosAssetsClient.UPSTREAM),
            "model_dir": str(self._model_dir) if self._model_dir is not None else None,
            "model_path": str(self._model_path),
            "tokenizer_path": str(self._tokenizer_path),
            "device": self._device,
            "horizon": manifest.get("horizon", HoldingPeriod.D1.value),
            "calibrated_until": manifest.get("calibrated_until"),
            "eligible_candidate": bool(manifest.get("eligible_candidate", False)),
            "production_approved": False,
        }

    def finetune(
        self,
        train: list[tuple[list[list[float]], list[str]]],
        validation: list[tuple[list[list[float]], list[str]]],
        *,
        output: Path,
        epochs: int,
        seed: int,
    ) -> None:
        """以历史窗口统计量归一化，按验证损失保留最佳训练权重。"""
        import pandas as pd

        torch = self._torch
        model = self._predictor.model
        tokenizer = self._predictor.tokenizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        best_loss = float("inf")
        if not train or not validation:
            raise ValueError("Kronos 微调训练集或验证集为空")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for _ in range(epochs):
                for training, samples in ((True, train), (False, validation)):
                    model.train(training)
                    losses = []
                    order = np.random.default_rng(seed).permutation(len(samples)) if training else range(len(samples))
                    for offset in range(0, len(samples), 4):
                        batch = [samples[int(index)] for index in order[offset : offset + 4]]
                        values = np.asarray([row[0] for row in batch], dtype=np.float32)
                        history = values[:, :-2, :]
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
                                [self._time_features(pd.Series(pd.to_datetime(row[1]))).to_numpy() for row in batch]
                            ),
                            device=device,
                            dtype=torch.float32,
                        )
                        with torch.no_grad():
                            coarse, fine = tokenizer.encode(tensor, half=True)
                        with torch.set_grad_enabled(training):
                            logits = model(coarse[:, :-1], fine[:, :-1], stamps[:, :-1])
                            loss, _, _ = model.head.compute_loss(
                                logits[0][:, -2:],
                                logits[1][:, -2:],
                                coarse[:, -2:],
                                fine[:, -2:],
                            )
                            if training:
                                optimizer.zero_grad(set_to_none=True)
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                                optimizer.step()
                        losses.append(float(loss.detach().cpu()))
                    if not training and float(np.mean(losses)) < best_loss:
                        best_loss = float(np.mean(losses))
                        model.save_pretrained(output)
        if not np.isfinite(best_loss):
            raise ValueError("Kronos 微调未生成有效权重")
        restored: Any = type(model).from_pretrained(str(output), local_files_only=True)
        model.load_state_dict(restored.state_dict())
        model.eval()
