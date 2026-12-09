"""离线与运行时共享的 TimesFM / Kronos 通用底座加载组装入口。

仅装配模型注册表、Kronos 资产解析、隔离底座 Agent、BaseModelSelector 与
BaseModelFactorService，不依赖线上预设、在线预测器、行情采集器或账本状态。
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from src.agents.base_artifact import BaseArtifactStore
from src.agents.kronos import KronosAgent
from src.agents.timesfm import TimesFMAgent
from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.contracts.domains.kronos import KronosActiveAssets
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.repositories.kronos_experiment import KronosExperimentRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.services.prediction.base_model_factors import (
    BaseModelFactorService,
    BaseModelSelector,
    SelectedBaseModels,
)

logger = LogManager.get_logger(__name__)

KLineLoader = Callable[[str, str, datetime, int], list[KLineBar]]


@LogManager.trace_class
class BaseModelDependencies:
    """隔离装配 TimesFM / Kronos LoRA 通用底座的选择、校验与因果因子服务。"""

    def __init__(
        self,
        settings: Settings,
        *,
        model_registry_repo: ModelRegistryRepository | None = None,
        kronos_repo: KronosExperimentRepository | None = None,
        kline_loader: KLineLoader | None = None,
        verify_checksum: bool = True,
        verify_frozen_assets: bool = True,
    ) -> None:
        self._settings = settings
        self._verify_checksum = verify_checksum
        self._verify_frozen_assets = verify_frozen_assets
        self._verified_asset_stat_cache: dict[
            tuple[str, str | None, str, str | None],
            tuple[tuple[str, ...], tuple[tuple[str, int, int], ...]],
        ] = {}
        self.model_registry_repo = model_registry_repo or ModelRegistryRepository(settings.database_path)
        self.kronos_repo = kronos_repo or KronosExperimentRepository(
            settings.resolved_data_dir / "kronos",
        )
        self.timesfm = self.build_timesfm_agent(settings)
        self.kronos = self.build_kronos_agent(settings, self.kronos_repo, kline_loader=kline_loader)
        self.base_model_selector = BaseModelSelector(
            self.model_registry_repo,
            verify_checksum=verify_checksum,
        )
        self.base_model_factors = BaseModelFactorService(
            timesfm_loader=self._load_timesfm_base,
            kronos_loader=self._load_kronos_base,
            model_verifier=self._verify_frozen_models if verify_frozen_assets else None,
        )

    @staticmethod
    def _snapshot_paths_stat(paths: tuple[str, ...]) -> tuple[tuple[str, int, int], ...] | None:
        """收集给定路径集合下所有文件的 (相对路径, 字节数, mtime_ns) 统计签名，任意缺失返回 None。"""
        entries: list[tuple[str, int, int]] = []
        for raw in paths:
            target = Path(raw)
            if not target.exists():
                return None
            if target.is_file():
                st = target.stat()
                entries.append((raw, st.st_size, st.st_mtime_ns))
            elif target.is_dir():
                for child in sorted(target.rglob("*")):
                    if child.is_file():
                        st = child.stat()
                        entries.append((str(child), st.st_size, st.st_mtime_ns))
        return tuple(entries)

    def _verify_frozen_models(self, models: SelectedBaseModels) -> None:
        """在命中或写入预测缓存前统一复核冻结 TimesFM / Kronos 产物与外部资产完整性。"""
        cache_key = (
            models.timesfm.model_id,
            models.timesfm.checksum_sha256,
            models.kronos.model_id,
            models.kronos.checksum_sha256,
        )
        cached = self._verified_asset_stat_cache.get(cache_key)
        if cached is not None:
            tracked_paths, expected_sig = cached
            current_sig = self._snapshot_paths_stat(tracked_paths)
            if current_sig is not None and current_sig == expected_sig:
                return
        tfm_assets = BaseArtifactStore.resolve_and_verify_frozen_assets(
            models.timesfm,
            "timesfm",
            verify_checksum=self._verify_checksum,
            require_complete=True,
        )
        kr_assets = BaseArtifactStore.resolve_and_verify_frozen_assets(
            models.kronos,
            "kronos",
            verify_checksum=self._verify_checksum,
            require_complete=True,
        )
        raw_paths: list[str] = [
            str(models.timesfm.artifact_dir),
            str(models.kronos.artifact_dir),
        ]
        for candidate in (tfm_assets.backbone, kr_assets.source_path, kr_assets.tokenizer_path):
            if candidate is not None and Path(candidate).exists():
                raw_paths.append(str(candidate))
        tracked = tuple(dict.fromkeys(raw_paths))
        sig = self._snapshot_paths_stat(tracked)
        if sig is not None:
            self._verified_asset_stat_cache[cache_key] = (tracked, sig)

    def _load_timesfm_base(self, entry: ModelRegistryEntry) -> TimesFMAgent:
        """按注册表条目校验并构造加载 LoRA 通用底座检查点的隔离 TimesFM 实例。"""
        return self.load_timesfm_base(
            self.timesfm,
            entry,
            verify_checksum=self._verify_checksum,
            verify_frozen_assets=self._verify_frozen_assets,
        )

    def _load_kronos_base(self, entry: ModelRegistryEntry) -> KronosAgent:
        """按注册表条目校验并构造加载 LoRA 通用底座检查点的隔离 Kronos 实例。"""
        return self.load_kronos_base(
            self.kronos,
            entry,
            verify_checksum=self._verify_checksum,
            verify_frozen_assets=self._verify_frozen_assets,
        )

    @staticmethod
    def resolve_kronos_assets(kronos_repo: KronosExperimentRepository) -> KronosActiveAssets | None:
        """动态读取已登记的 Kronos 资产路径，并在缺失时补全默认上游源码目录。"""
        assets = kronos_repo.get_active_assets()
        if assets is None:
            return None
        if assets.source:
            return assets
        return assets.model_copy(update={"source": str(kronos_repo.upstream_source_dir)})

    @classmethod
    def build_timesfm_agent(
        cls,
        settings: Settings,
        *,
        checkpoint_path: str | None = None,
        context_length: int | None = None,
        calibration_slope: float = 1.0,
        calibration_intercept: float = 0.0,
        is_enabled: bool = True,
    ) -> TimesFMAgent:
        """构造通用底座推理用的隔离 TimesFM Agent（不耦合线上多因子预测后端配置）。"""
        return TimesFMAgent(
            is_enabled=is_enabled,
            checkpoint_path=checkpoint_path if checkpoint_path is not None else settings.timesfm_checkpoint,
            device=settings.timesfm_device,
            context_length=context_length if context_length is not None else settings.timesfm_context_length,
            calibration_slope=calibration_slope,
            calibration_intercept=calibration_intercept,
        )

    @classmethod
    def build_kronos_agent(
        cls,
        settings: Settings,
        kronos_repo: KronosExperimentRepository,
        *,
        kline_loader: KLineLoader | None = None,
        is_enabled: bool = True,
        freeze_assets: bool = True,
    ) -> KronosAgent:
        """构造通用底座推理用的隔离 Kronos Agent，离线模式默认静态绑定已解析资产避免动态切换。"""
        assets = cls.resolve_kronos_assets(kronos_repo)
        kwargs: dict[str, Any] = {
            "is_enabled": is_enabled,
            "source": assets.source if assets is not None else None,
            "model_path": assets.model if assets is not None else None,
            "tokenizer_path": assets.tokenizer if assets is not None else None,
            "device": settings.kronos_device,
            "context_length": settings.kronos_context_length,
            "assets_resolver": None if freeze_assets else (lambda: cls.resolve_kronos_assets(kronos_repo)),
        }
        if kline_loader is not None:
            kwargs["kline_loader"] = kline_loader
        return KronosAgent(**kwargs)

    @staticmethod
    def load_timesfm_base(
        timesfm: TimesFMAgent,
        entry: ModelRegistryEntry,
        *,
        verify_checksum: bool = True,
        verify_frozen_assets: bool = False,
    ) -> TimesFMAgent:
        """复用 BaseArtifactStore 校验并加载指定 TimesFM LoRA 底座检查点。"""
        return BaseArtifactStore.load_timesfm(
            timesfm,
            entry,
            verify_checksum=verify_checksum,
            verify_frozen_assets=verify_frozen_assets,
        )

    @staticmethod
    def load_kronos_base(
        kronos: KronosAgent,
        entry: ModelRegistryEntry,
        *,
        verify_checksum: bool = True,
        verify_frozen_assets: bool = False,
    ) -> KronosAgent:
        """复用 BaseArtifactStore 校验并加载指定 Kronos LoRA 底座检查点。"""
        return BaseArtifactStore.load_kronos(
            kronos,
            entry,
            verify_checksum=verify_checksum,
            verify_frozen_assets=verify_frozen_assets,
        )
