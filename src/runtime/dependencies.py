"""应用级共享业务依赖。"""

import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator, Generator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from threading import Event, Lock, Thread
from typing import ClassVar, Literal
from uuid import uuid4

import httpx

from src.agents.fusion import FusionModelAgent
from src.agents.gold_unified import GoldUnifiedAgent
from src.agents.hmm import HMMRegimeAgent
from src.agents.kronos import KLineLoader, KronosAgent
from src.agents.lightgbm import LightGBMAgent
from src.agents.news import NewsAgent
from src.agents.qlib import QlibAgent
from src.agents.timesfm import TimesFMAgent
from src.agents.timesfm_multifactor import TimesFMMultiFactorAgent
from src.clients.external_bars import ExternalBarClient
from src.clients.fx_rate import FXRateClient
from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.contracts.domains.decision import RiskBudget
from src.contracts.domains.feature import NetReturnModelProtocol
from src.contracts.domains.kronos import KronosActiveAssets
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.contracts.domains.product import FeeRule
from src.contracts.domains.reference_quote import ReferenceQuote
from src.contracts.enums.trading import DataQualityState, HoldingPeriod, SessionMode
from src.contracts.schemas.fusion import FullPipelineSearchReport
from src.contracts.schemas.jd_auth import JDAuthStatusResponse
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
from src.repositories.gold_unified import GoldUnifiedRepository
from src.repositories.jd_collection import JDCollectionRepository
from src.repositories.kronos_experiment import KronosExperimentRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelFamily, ModelRegistryRepository
from src.repositories.product import ProductRepository
from src.repositories.qlib_experiment import QlibExperimentRepository
from src.repositories.quote import QuoteRepository
from src.repositories.reference_quote import ReferenceQuoteRepository
from src.repositories.runtime_state import RuntimeStateRepository
from src.repositories.timesfm_experiment import TimesFMExperimentRepository
from src.runtime.base_model_dependencies import BaseModelDependencies
from src.services.decision.decision_engine import DecisionEngine
from src.services.decision.position_state_machine import PositionStateMachine
from src.services.decision.strategy_evaluation import StrategyEvaluationService
from src.services.execution.backtest_service import BacktestService
from src.services.execution.execution_adapter import ExecutionAdapter
from src.services.execution.jd_sim_runner import JDSimAutoTrader
from src.services.execution.live_trading import LiveAuxiliaryStrategy, LiveTradingService
from src.services.execution.paper_trading import PaperTradingService
from src.services.execution.reconciliation import ReconciliationService
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.gold_unified.pipeline_service import GoldUnifiedPipelineService
from src.services.jd_gold.gateway import JDGoldGateway
from src.services.jd_gold.holdings import JDHoldingsCollector
from src.services.kronos.backtest_engine import KronosBacktestEngine
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.kronos.pipeline_service import KronosPipelineService
from src.services.kronos.trainer import KronosTrainer
from src.services.market.bar_collector import MarketBarCollector
from src.services.market.collector_quality import CollectorQualityAnalyzer
from src.services.market.data_quality import DataQualityGuard
from src.services.market.live_quotes import LiveQuoteCollector
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.bar_aligned_fusion import BarAlignedFusionModel
from src.services.prediction.base_model_factors import (
    BaseModelFactorService,
    BaseModelSelector,
)
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_experiment import FullPipelineExperimentService
from src.services.prediction.full_pipeline_search import FullPipelineSearchService
from src.services.prediction.fusion_training import FusionTrainingService
from src.services.prediction.model_registry_service import ModelRegistryService
from src.services.prediction.predictor import HorizonMappedModel, ModelPredictor
from src.services.prediction.training_pipeline import TrainingPipelineService
from src.services.prediction.universal_base_trainer import UniversalBaseTrainer
from src.services.qlib.backtest_engine import QlibBacktestEngine
from src.services.qlib.dataset_builder import QlibDatasetBuilder
from src.services.qlib.pipeline_service import QlibPipelineService
from src.services.qlib.runtime_bridge import QlibRuntimeBridge
from src.services.qlib.signal_service import QlibSignalService
from src.services.risk.alert_service import AlertService
from src.services.risk.news_risk import NewsRiskEngine
from src.services.risk.news_sync import NewsSyncService
from src.services.risk.risk_engine import RiskEngine
from src.services.timesfm.backtest_engine import TimesFMBacktestEngine
from src.services.timesfm.dataset_builder import TimesFMDatasetBuilder
from src.services.timesfm.pipeline_service import TimesFMPipelineService
from src.services.timesfm.trainer import TimesFMTrainer

logger = LogManager.get_logger(__name__)


@dataclass(frozen=True)
class _RuntimeSwapSnapshot:
    """热切换前运行期主预测器、HMM 与按标的路由快照，供发布失败回滚恢复。"""

    canonical_id: str
    primary_model: NetReturnModelProtocol | None
    primary_hmm: HMMRegimeAgent | None
    has_instrument_model: bool
    instrument_model: NetReturnModelProtocol | None
    has_instrument_hmm: bool
    instrument_hmm: HMMRegimeAgent | None
    has_instrument_hmm_id: bool
    instrument_hmm_id: str | None


@LogManager.trace_class(exclude=("background_collection", "gold_unified_consumer", "kronos_file_lock"))
class RuntimeDependencies:
    """统一构造并共享账本、行情仓储和配置相关服务。"""

    _MAX_QUALITY_GUARDS: ClassVar[int] = 1024

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.training_lock = Lock()
        self.qlib_lock = Lock()
        self.timesfm_lock = Lock()
        self.kronos_lock = Lock()
        self.backtest_lock = Lock()
        self.state_store = RuntimeStateRepository(settings.database_path)
        self.products = ProductRepository(database_path=settings.database_path)
        self.factor_store = FactorStoreRepository(settings.database_path)
        self.model_registry_repo = ModelRegistryRepository(settings.database_path)
        self.position_states = PositionStateMachine(
            state_store=self.state_store,
            cooldown_seconds=settings.signal_cooldown_seconds,
        )
        self.hmm: HMMRegimeAgent | None = (
            HMMRegimeAgent(n_states=settings.hmm_n_states) if settings.hmm_enabled else None
        )
        self._default_primary_hmm: HMMRegimeAgent | None = self.hmm
        self.calendar = SessionCalendar(holidays=list(settings.trading_holidays))
        self.collector_quality = CollectorQualityAnalyzer(calendar=self.calendar)
        fee_rule = FeeRule(buy_fee_rate=settings.buy_fee_rate, sell_fee_rate=settings.sell_fee_rate)
        self.ledger = ShadowLedger(
            initial_cash=settings.default_initial_cash,
            fee_rule=fee_rule,
            state_store=self.state_store,
            scope="live",
        )
        self.paper_ledger = ShadowLedger(
            initial_cash=settings.default_initial_cash,
            fee_rule=fee_rule,
            state_store=self.state_store,
            scope="paper",
        )
        self.quotes = QuoteRepository(storage_dir=settings.resolved_data_dir, database_path=settings.database_path)
        self.timesfm = self._build_timesfm_agent(settings)
        kronos_experiment_dir = settings.resolved_kronos_experiment_dir
        kronos_repo = KronosExperimentRepository(kronos_experiment_dir)
        self._kronos_repo = kronos_repo
        kronos_builder = KronosDatasetBuilder(
            MarketBarRepository(settings.database_path),
            self.calendar,
            fee_rule=fee_rule,
        )
        self.kronos = self._build_kronos_agent(settings, kronos_repo, kronos_builder.load_pit_window)
        self.base_model_selector = BaseModelSelector(self.model_registry_repo)
        self.base_model_factors = BaseModelFactorService(
            timesfm_loader=self._load_timesfm_base,
            kronos_loader=self._load_kronos_base,
        )
        self.model: NetReturnModelProtocol | None = self._build_predictor_model(
            settings,
            self.timesfm,
            kronos_repo=kronos_repo,
            kronos_kline_loader=kronos_builder.load_pit_window,
        )
        if self.model is not None:
            self.model = self._bind_fusion_bar_features(self.model)
        self.news = NewsRiskEngine(state_store=self.state_store)
        self.news_agent = (
            NewsAgent(
                base_url=settings.openai_base_url,
                model=settings.openai_model,
                api_key=settings.openai_api_key.get_secret_value(),
                timeout_seconds=settings.openai_timeout_seconds,
            )
            if settings.news_enabled
            else None
        )
        self.jd_http = httpx.AsyncClient(
            timeout=settings.jd_timeout_seconds,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
        self.fx_client = FXRateClient(self.jd_http)
        self.jd_gold = JDGoldGateway(self.jd_http, settings)
        jd_collection = JDCollectionRepository(settings.database_path)
        self.jd_holdings = JDHoldingsCollector(
            self.jd_gold,
            jd_collection,
            enabled=settings.jd_holdings_sync_enabled,
            interval=settings.jd_holdings_sync_interval_seconds,
        )
        self.news_sync = NewsSyncService(
            jd_gold=self.jd_gold,
            news_engine=self.news,
            news_agent=self.news_agent,
            repository=jd_collection,
            enabled=settings.news_sync_enabled,
            interval_seconds=settings.news_sync_interval_seconds,
            page_size=settings.news_sync_page_size,
        )
        bridge_callback = self._bridge_reference_quote if settings.synthetic_paper_quote_enabled else None
        self.live_quotes = LiveQuoteCollector(
            self.jd_gold.client,
            ReferenceQuoteRepository(
                storage_dir=settings.resolved_data_dir / "references",
                database_path=settings.database_path,
                import_jsonl_on_read=False,
            ),
            enabled=settings.live_quotes_enabled,
            interval_seconds=settings.live_quotes_interval_seconds,
            stale_seconds=settings.stale_quote_threshold_seconds,
            product_codes=settings.live_quotes_products,
            on_quote_saved=bridge_callback,
            fx_client=self.fx_client,
            fx_repository=jd_collection,
        )
        self.external_bar_http = ExternalBarClient.create_http_client()
        self.external_bar_client = ExternalBarClient(self.external_bar_http)
        self.market_bars = MarketBarCollector(
            self.jd_gold,
            MarketBarRepository(settings.database_path),
            enabled=settings.market_bars_enabled,
            interval_seconds=settings.market_bars_interval_seconds,
            kline_products=settings.market_kline_products,
            kline_intervals=settings.market_kline_intervals,
            timesharing_intervals=settings.market_timesharing_intervals,
            external_bar_client=self.external_bar_client,
        )
        self.features = FeatureEngine(
            calendar=self.calendar,
            timesfm_agent=self.timesfm,
            news_engine=self.news,
            hmm_agent=self.hmm,
        )
        self.rfq = RFQExecutionEngine(fee_rule=fee_rule)
        self.training_pipeline = TrainingPipelineService(
            quotes=self.quotes,
            feature_engine=self.features,
            live_quotes=self.live_quotes,
            fee_rule=fee_rule,
            basis_reference_product=settings.basis_reference_product,
            default_product_code=settings.default_product_code,
            calendar=self.calendar,
            rfq_engine=self.rfq,
        )
        qlib_exporter = QlibDatasetBuilder(
            quotes=self.quotes,
            calendar=self.calendar,
            live_quotes=self.live_quotes,
            market_bars=self.market_bars,
            fee_rule=fee_rule,
            basis_reference_product=settings.basis_reference_product,
            default_product_code=settings.default_product_code,
            default_kline_products=settings.market_kline_products,
        )
        qlib_bridge = QlibRuntimeBridge(region=settings.qlib_region)
        qlib_experiment_dir = settings.resolved_qlib_experiment_dir
        self.qlib_research = QlibPipelineService(
            exporter=qlib_exporter,
            bridge=qlib_bridge,
            provider_uri=settings.resolved_qlib_provider_uri,
            experiment_dir=qlib_experiment_dir,
            experiment_repo=QlibExperimentRepository(qlib_experiment_dir),
            fee_rule=fee_rule,
            qlib_enabled=settings.qlib_enabled,
            predictor_backend=settings.predictor_backend,
            external_provider_uri=settings.resolved_qlib_external_provider_uri,
            active_model_dir=str(settings.resolved_qlib_model_dir) if settings.resolved_qlib_model_dir else None,
        )
        self._primary_instrument_id = self.products.resolve_canonical_id(settings.default_product_code)
        self.instrument_models: dict[str, NetReturnModelProtocol] = {}
        self.instrument_hmms: dict[str, HMMRegimeAgent] = {}
        self.instrument_hmm_ids: dict[str, str] = {}
        if self.model is not None:
            self.instrument_models[self._primary_instrument_id] = self.model
        if self.hmm is not None:
            self.instrument_hmms[self._primary_instrument_id] = self.hmm
        self.predictor = ModelPredictor(fee_rule=fee_rule, model=self.model)
        self.fusion_training = FusionTrainingService(
            factor_store=self.factor_store,
            registry=self.model_registry_repo,
            models_root=settings.resolved_data_dir / "models",
        )
        self.universal_base_trainer = UniversalBaseTrainer(
            market_bars=MarketBarRepository(settings.database_path),
            registry=self.model_registry_repo,
            models_root=settings.resolved_data_dir / "models",
            timesfm_agent=self.timesfm,
            kronos_agent=self.kronos,
        )
        self.gold_unified_repo = GoldUnifiedRepository(settings.database_path)
        self.gold_unified_pipeline = GoldUnifiedPipelineService(
            self.gold_unified_repo,
            version_root_dir=settings.resolved_data_dir / "models" / "gold_unified",
            market_bars=MarketBarRepository(settings.database_path),
        )
        self.model_registry = ModelRegistryService(
            self.model_registry_repo,
            primary_instrument_id=self._primary_instrument_id,
            normalize_instrument_id=self.products.resolve_canonical_id,
            resolve_instrument_aliases=self.products.resolve_alias_group,
            on_swap_gold_unified=self._swap_runtime_gold_unified,
            on_swap_instrument_predictor=self._swap_runtime_predictor,
            on_swap_instrument_hmm=self._swap_runtime_hmm,
            on_swap_instrument_hmm_version=self._swap_runtime_hmm,
            on_sync_instrument_hmm=self._sync_effective_hmm_for_instrument,
            on_validate_entry=self._validate_runtime_promotion,
            get_primary_serving=self._inspect_primary_serving,
            get_active_model=self._inspect_active_model,
            capture_runtime_state=self._capture_runtime_swap_state,
            restore_runtime_state=self._restore_runtime_swap_state,
        )
        self._restore_registered_champions(settings)
        self.fusion_pipeline_search_repo = FusionPipelineSearchRepository(
            settings.resolved_data_dir / "fusion_pipeline_search"
        )
        intraday_search_dir = settings.resolved_data_dir / "fusion_pipeline_search" / "intraday"
        self.intraday_fusion_search_repo = FusionPipelineSearchRepository(
            intraday_search_dir,
            registry_dir=intraday_search_dir,
        )
        self.full_pipeline_evaluator = FullPipelineEvaluator(
            market_bars=MarketBarRepository(settings.database_path),
            products=self.products,
            base_selector=self.base_model_selector,
            base_factor_service=self.base_model_factors,
        )
        self.full_pipeline_search = FullPipelineSearchService(evaluator=self.full_pipeline_evaluator)
        preset_reports = self._load_fusion_pipeline_presets(settings)
        self.full_pipeline_experiment = FullPipelineExperimentService(
            market_bars=MarketBarRepository(settings.database_path),
            products=self.products,
            fusion_training=self.fusion_training,
            model_registry_repo=self.model_registry_repo,
            model_registry_service=self.model_registry,
            evaluator=self.full_pipeline_evaluator,
            preset_reports=preset_reports,
            search_repo=self.fusion_pipeline_search_repo,
            intraday_search_repo=self.intraday_fusion_search_repo,
            quote_repo=self.quotes,
        )
        policy = settings.decision_net_return_policy
        self.decision = DecisionEngine(
            calendar=self.calendar,
            fee_rule=fee_rule,
            news_engine=self.news,
            cooldown_seconds=settings.signal_cooldown_seconds,
            max_spread_pct=settings.spread_anomaly_threshold,
            edge_threshold=policy.entry_threshold if policy else 0.001,
            exit_threshold=policy.exit_threshold if policy else -0.005,
            use_lcb_gate=policy.use_lcb_gate if policy else True,
            fusion_risk_weights=(policy.lambda_downside, policy.lambda_uncertainty) if policy else None,
            allow_position_additions=policy.allow_position_additions if policy else True,
            regime_drawdown_gate_pct=policy.regime_drawdown_gate_pct if policy else 0.0,
            regime_drawdown_force_exit=policy.regime_drawdown_force_exit if policy else False,
            regime_drawdown_reentry_ratio=policy.regime_drawdown_reentry_ratio if policy else 0.5,
            regime_drawdown_lookback_days=policy.regime_drawdown_lookback_days if policy else 28,
        )
        risk_budget = RiskBudget(
            daily_loss_trigger_pct=settings.daily_loss_trigger_pct,
            weekly_loss_trigger_pct=settings.weekly_loss_trigger_pct,
        )
        self.risk = RiskEngine(risk_budget=risk_budget, fee_rule=fee_rule)
        timesfm_experiment_dir = settings.resolved_timesfm_experiment_dir
        timesfm_builder = TimesFMDatasetBuilder(
            self.quotes,
            self.calendar,
            live_quotes=self.live_quotes,
            market_bars=self.market_bars,
            fee_rule=fee_rule,
            basis_reference_product=settings.basis_reference_product,
            default_product_code=settings.default_product_code,
        )
        timesfm_repo = TimesFMExperimentRepository(timesfm_experiment_dir)
        timesfm_trainer = TimesFMTrainer(
            timesfm_builder,
            self.timesfm,
            timesfm_repo,
            timesfm_experiment_dir,
            agent_factory=self._create_offline_timesfm_agent,
        )
        self.timesfm_pipeline = TimesFMPipelineService(
            builder=timesfm_builder,
            trainer=timesfm_trainer,
            backtest=TimesFMBacktestEngine(
                timesfm_builder,
                timesfm_trainer,
                self.timesfm,
                self.decision,
                self.risk,
                fee_rule,
                agent_factory=self._create_offline_timesfm_agent,
                execution_delay_seconds=settings.backtest_rfq_delay_seconds,
            ),
            experiment_repo=timesfm_repo,
            data_root=settings.resolved_data_dir,
            dataset_dir=settings.resolved_timesfm_dataset_dir,
            experiment_dir=timesfm_experiment_dir,
            timesfm_enabled=settings.timesfm_enabled,
            predictor_backend=settings.predictor_backend,
            active_model_dir=str(settings.resolved_timesfm_model_dir) if settings.resolved_timesfm_model_dir else None,
            default_model_output_dir=lambda: self.default_model_output_dir("timesfm"),
        )
        self.alerts = AlertService(fee_rule=fee_rule, state_store=self.state_store)
        self.qlib_backtest = QlibBacktestEngine(self.qlib_research, calendar=self.calendar)
        self.qlib_signal = QlibSignalService(
            self.qlib_research,
            alerts=self.alerts,
            ledger=self.ledger,
            default_model_dir=str(settings.resolved_qlib_model_dir) if settings.resolved_qlib_model_dir else None,
            default_buy_thresh=settings.qlib_au9999_buy_thresh,
            default_sell_thresh=settings.qlib_au9999_sell_thresh,
            default_trade_grams=settings.qlib_au9999_trade_unit_grams,
            default_spread_pct=settings.live_reference_spread_pct,
        )
        self.reconciliation = ReconciliationService()
        self.strategy_eval = StrategyEvaluationService(
            feature_engine=self.features,
            predictor=self.predictor,
            decision_engine=self.decision,
            risk_engine=self.risk,
            portfolio_max_gold_exposure_pct=settings.portfolio_max_gold_exposure_pct,
        )
        self.execution = ExecutionAdapter(ledger=self.ledger, is_live_enabled=False, state_store=self.state_store)
        self.paper_execution = ExecutionAdapter(
            ledger=self.paper_ledger,
            is_live_enabled=False,
            state_store=self.state_store,
            kill_switch_checker=self.execution.is_kill_switch_active,
        )
        self.backtest = BacktestService(
            quotes=self.quotes,
            feature_engine=self.features,
            predictor=self.predictor,
            decision_engine=self.decision,
            risk_engine=self.risk,
            fee_rule=fee_rule,
            calendar=self.calendar,
            training_pipeline=self.training_pipeline,
            default_product_code=settings.default_product_code,
            execution_delay_seconds=settings.backtest_rfq_delay_seconds,
        )
        self.paper = PaperTradingService(
            quotes=self.quotes,
            ledger=self.paper_ledger,
            feature_engine=self.features,
            predictor=self.predictor,
            decision_engine=self.decision,
            risk_engine=self.risk,
            rfq_engine=RFQExecutionEngine(fee_rule=fee_rule, max_fill_grams=settings.rfq_max_fill_grams),
            execution_adapter=self.paper_execution,
            jd_gold=self.jd_gold,
            live_quotes=self.live_quotes,
            synthetic_quote_enabled=settings.synthetic_paper_quote_enabled,
            synthetic_reference_product=settings.synthetic_paper_reference_product,
            synthetic_spread_pct=settings.synthetic_paper_spread_pct,
            basis_reference_product=settings.basis_reference_product,
            timesfm_enabled=settings.timesfm_enabled,
            timesfm_context_length=self.timesfm.context_length,
            portfolio_max_gold_exposure_pct=settings.portfolio_max_gold_exposure_pct,
            state_store=self.state_store,
            strategy_eval=self.strategy_eval,
            market_bars=MarketBarRepository(settings.database_path),
            quote_max_age_seconds=settings.decision_quote_max_age_seconds,
            execution_delay_seconds=settings.paper_execution_delay_seconds,
        )
        self.jd_sim_trader = JDSimAutoTrader(
            self.paper,
            enabled=settings.jd_sim_auto_trade_enabled,
            interval_seconds=settings.jd_sim_auto_trade_interval_seconds,
            product_code=settings.jd_sim_auto_trade_product_code or settings.default_product_code,
            trade_grams=settings.jd_sim_auto_trade_grams or settings.default_trade_grams,
            bank=settings.jd_sim_auto_trade_bank,
            news_risk=self.news,
        )
        live_aux_strategies = self._build_live_auxiliary_strategies(settings, fee_rule)
        self.live = LiveTradingService(
            quotes=self.quotes,
            ledger=self.ledger,
            feature_engine=self.features,
            predictor=self.predictor,
            decision_engine=self.decision,
            risk_engine=self.risk,
            alert_service=self.alerts,
            reconciliation_service=self.reconciliation,
            execution_adapter=self.execution,
            jd_gold=self.jd_gold,
            live_quotes=self.live_quotes,
            state_store=self.state_store,
            session_calendar=self.calendar,
            live_reference_assist_enabled=settings.live_reference_assist_enabled,
            live_reference_spread_pct=settings.live_reference_spread_pct,
            basis_reference_product=settings.basis_reference_product,
            default_initial_cash=settings.default_initial_cash,
            timesfm_enabled=settings.timesfm_enabled,
            timesfm_context_length=self.timesfm.context_length,
            portfolio_max_gold_exposure_pct=settings.portfolio_max_gold_exposure_pct,
            strategy_eval=self.strategy_eval,
            auxiliary_strategies=live_aux_strategies,
            quote_max_age_seconds=settings.decision_quote_max_age_seconds,
        )
        kronos_trainer = KronosTrainer(
            kronos_builder,
            self.kronos,
            kronos_repo,
            kronos_experiment_dir,
            agent_factory=self._create_offline_kronos_agent,
        )
        kronos_backtest = KronosBacktestEngine(
            kronos_builder,
            kronos_trainer,
            self.kronos,
            self.decision,
            self.risk,
            fee_rule,
            agent_factory=self._create_offline_kronos_agent,
            execution_delay_seconds=settings.backtest_rfq_delay_seconds,
        )
        self.kronos_pipeline = KronosPipelineService(
            builder=kronos_builder,
            trainer=kronos_trainer,
            backtest=kronos_backtest,
            experiment_repo=kronos_repo,
            kronos_agent=self.kronos,
            data_root=settings.resolved_data_dir,
            dataset_dir=settings.resolved_kronos_dataset_dir,
            experiment_dir=kronos_experiment_dir,
            kronos_enabled=settings.kronos_enabled,
            predictor_backend=settings.predictor_backend,
            active_model_dir=str(settings.resolved_kronos_model_dir) if settings.resolved_kronos_model_dir else None,
            device=settings.kronos_device,
            default_model_output_dir=lambda: self.default_model_output_dir("kronos"),
        )
        self._quality_guards_lock = Lock()
        self.quality_guards: OrderedDict[tuple[str, str], DataQualityGuard] = OrderedDict()

    def _build_live_auxiliary_strategies(
        self,
        settings: Settings,
        fee_rule: FeeRule,
    ) -> list[LiveAuxiliaryStrategy]:
        """按配置加载并绑定实盘并行评估的辅助策略（单策略加载失败记录告警不阻断主流程）。"""
        loaded_strategies: list[LiveAuxiliaryStrategy] = []
        for cfg in settings.live_auxiliary_strategies:
            try:
                entry = self.model_registry_repo.get(cfg.model_id)
                if entry is None or entry.family != "fusion_lgb":
                    logger.warning(
                        "跳过实盘辅助策略 %s：注册表未找到 fusion_lgb 模型 %s",
                        cfg.strategy_id,
                        cfg.model_id,
                    )
                    continue
                agent = FusionModelAgent(entry.artifact_dir, verify_checksum=True)
                bound_model = self._bind_fusion_bar_features(agent)
                aux_predictor = ModelPredictor(fee_rule=fee_rule, model=bound_model)
                aux_decision = DecisionEngine(
                    calendar=self.calendar,
                    fee_rule=fee_rule,
                    news_engine=self.news,
                    cooldown_seconds=cfg.cooldown_seconds,
                    max_spread_pct=settings.spread_anomaly_threshold,
                    edge_threshold=cfg.entry_threshold,
                    exit_threshold=cfg.exit_threshold,
                    use_lcb_gate=cfg.use_lcb_gate,
                    fusion_risk_weights=(cfg.lambda_downside, cfg.lambda_uncertainty),
                    allow_position_additions=cfg.allow_position_additions,
                )
                aux_eval = StrategyEvaluationService(
                    feature_engine=self.features,
                    predictor=aux_predictor,
                    decision_engine=aux_decision,
                    risk_engine=self.risk,
                    portfolio_max_gold_exposure_pct=settings.portfolio_max_gold_exposure_pct,
                )
                loaded_strategies.append(
                    LiveAuxiliaryStrategy(
                        strategy_id=cfg.strategy_id,
                        strategy_label=cfg.strategy_label,
                        strategy_eval=aux_eval,
                        model_id=entry.model_id,
                        session_mode=SessionMode(cfg.session_mode) if cfg.session_mode is not None else None,
                        holdout_verified=cfg.holdout_verified,
                        verification_note=cfg.verification_note,
                    )
                )
            except Exception as exc:
                logger.warning("加载实盘辅助策略 %s（model_id=%s）失败：%s", cfg.strategy_id, cfg.model_id, exc)
        return loaded_strategies

    def _load_fusion_pipeline_presets(
        self,
        settings: Settings,
    ) -> dict[tuple[str, str, str], FullPipelineSearchReport]:
        """校验并加载配置中声明的主流程参数搜索推荐报告，按标的/品种/周期作用域唯一绑定。"""
        presets: dict[tuple[str, str, str], FullPipelineSearchReport] = {}
        for raw_id in settings.fusion_pipeline_preset_reports:
            run_id = raw_id.strip()
            if not run_id:
                raise ValueError("FUSION_PIPELINE_PRESET_REPORTS 包含空白报告 ID")
            report = self.fusion_pipeline_search_repo.load(run_id)
            FullPipelineSearchService.validate_recommended_report(report)
            scope_key = (report.instrument_id, report.kline_product, report.kline_interval)
            if scope_key in presets:
                raise ValueError(f"作用域 {scope_key} 重复配置了多份推荐报告：{presets[scope_key].run_id} 与 {run_id}")
            presets[scope_key] = report
        return presets

    def _swap_runtime_gold_unified(self, model: NetReturnModelProtocol) -> None:
        """热切换黄金联合模型为主预测器，并同步更新主标的路由指针。"""
        self.model = model
        self.instrument_models[self._primary_instrument_id] = model
        self.predictor.swap_model(model)

    def _can_registry_manage_primary_predictor(self) -> bool:
        """判断当前后端与模型目录配置是否允许注册表恢复或热切换主预测器。"""
        backend = self.settings.predictor_backend
        if backend == "fusion":
            return self.settings.resolved_fusion_model_dir is None
        if backend == "auto":
            return (
                self.settings.resolved_fusion_model_dir is None
                and self.settings.resolved_qlib_model_dir is None
                and not self.settings.lightgbm_model_dir
                and self.settings.resolved_timesfm_model_dir is None
                and self.settings.resolved_kronos_model_dir is None
            )
        return False

    @staticmethod
    def _inspect_model_identity(info: dict[str, object] | None) -> tuple[ModelFamily | None, str | None]:
        """从已挂载模型元信息提取统一家族与版本标识。"""
        if not info:
            return None, None
        if info.get("model_family") == "gold_unified":
            vid = info.get("version_id") or info.get("model_id")
            return "gold_unified", str(vid) if vid else None
        backend = str(info.get("backend") or "")
        if backend == "fusion":
            mid = info.get("model_id") or info.get("model_version")
            return "fusion_lgb", str(mid) if mid else None
        if backend == "kronos":
            mid = info.get("model_id") or info.get("run_id") or info.get("model_version")
            return "kronos", str(mid) if mid else None
        if backend == "timesfm":
            mid = info.get("model_id") or info.get("run_id") or info.get("model_version")
            return "timesfm", str(mid) if mid else None
        model_version = str(info.get("model_version") or "")
        if model_version.startswith("qlib"):
            mid = info.get("run_id") or model_version
            return "qlib", str(mid)
        if model_version.startswith("lightgbm"):
            return "lightgbm", model_version
        if model_version.startswith("kronos"):
            return "kronos", str(info.get("run_id") or model_version)
        if model_version.startswith("timesfm"):
            return "timesfm", str(info.get("run_id") or model_version)
        return None, str(info.get("model_id") or info.get("version_id") or model_version or "") or None

    def _inspect_primary_serving(self) -> tuple[ModelFamily | None, str | None]:
        """以 ModelPredictor 实际挂载实例为准返回主 serving 家族与版本。"""
        return self._inspect_model_identity(self.predictor.get_model_info())

    def _inspect_active_model(self, family: ModelFamily, instrument_id: str) -> str | None:
        """按家族与规范标的查询运行期实际挂载的模型版本标识，避免将主模型误归给无路由次标的。"""
        if family == "gold_unified":
            serving_family, serving_id = self._inspect_primary_serving()
            return serving_id if serving_family == "gold_unified" else None
        canonical_id = self.products.resolve_canonical_id(instrument_id)
        if family == "hmm":
            return self.instrument_hmm_ids.get(canonical_id)
        if canonical_id == self._primary_instrument_id:
            serving_family, serving_id = self._inspect_primary_serving()
            return serving_id if serving_family == family else None
        model = self.instrument_models.get(canonical_id)
        if model is None:
            return None
        model_family, model_id = self._inspect_model_identity(model.get_model_info())
        return model_id if model_family == family else None

    def _capture_runtime_swap_state(self, family: ModelFamily, instrument_id: str) -> _RuntimeSwapSnapshot:
        """捕获热切换前主预测器、HMM 及指定标的路由引用。"""
        canonical_id = (
            self._primary_instrument_id
            if family == "gold_unified"
            else self.products.resolve_canonical_id(instrument_id)
        )
        return _RuntimeSwapSnapshot(
            canonical_id=canonical_id,
            primary_model=self.model,
            primary_hmm=self.hmm,
            has_instrument_model=canonical_id in self.instrument_models,
            instrument_model=self.instrument_models.get(canonical_id),
            has_instrument_hmm=canonical_id in self.instrument_hmms,
            instrument_hmm=self.instrument_hmms.get(canonical_id),
            has_instrument_hmm_id=canonical_id in self.instrument_hmm_ids,
            instrument_hmm_id=self.instrument_hmm_ids.get(canonical_id),
        )

    def _restore_runtime_swap_state(
        self,
        family: ModelFamily,
        instrument_id: str,
        snapshot: _RuntimeSwapSnapshot,
    ) -> None:
        """发布失败时恢复热切换前的运行期主预测器、HMM 与标的路由引用。"""
        _ = (family, instrument_id)
        canonical_id = snapshot.canonical_id
        self.model = snapshot.primary_model
        self.predictor.swap_model(snapshot.primary_model)
        self.hmm = snapshot.primary_hmm
        self.features.set_hmm_agent(snapshot.primary_hmm)
        if snapshot.has_instrument_model and snapshot.instrument_model is not None:
            self.instrument_models[canonical_id] = snapshot.instrument_model
        else:
            self.instrument_models.pop(canonical_id, None)
        if snapshot.has_instrument_hmm and snapshot.instrument_hmm is not None:
            self.instrument_hmms[canonical_id] = snapshot.instrument_hmm
        else:
            self.instrument_hmms.pop(canonical_id, None)
        if snapshot.has_instrument_hmm_id and snapshot.instrument_hmm_id is not None:
            self.instrument_hmm_ids[canonical_id] = snapshot.instrument_hmm_id
        else:
            self.instrument_hmm_ids.pop(canonical_id, None)

    def _validate_runtime_promotion(
        self,
        entry: ModelRegistryEntry,
        loaded: FusionModelAgent | HMMRegimeAgent | GoldUnifiedAgent,
    ) -> None:
        """晋升、回滚与恢复前统一校验研究准入限制、主后端优先级与 1w 持有期要求。"""
        if entry.family == "gold_unified":
            raise ValueError(
                f"黄金联合模型 {entry.model_id} 当前仅用于研究训练与离线验证（参考收益口径），"
                "暂不允许晋升或回滚为线上主积存金预测器"
            )
        if entry.family != "fusion_lgb" or not isinstance(loaded, FusionModelAgent):
            return
        canonical_id = self.products.resolve_canonical_id(entry.instrument_id)
        if canonical_id != self._primary_instrument_id:
            return
        if not self._can_registry_manage_primary_predictor():
            raise ValueError(
                f"当前预测器配置（predictor_backend={self.settings.predictor_backend}）已固定主预测器，"
                f"禁止通过注册表热切换覆盖主标的 {entry.instrument_id} 预测器"
            )
        raw_horizons = loaded.get_model_info().get("horizons")
        horizons = [
            item if isinstance(item, HoldingPeriod) else HoldingPeriod(str(item))
            for item in (raw_horizons if isinstance(raw_horizons, list) else [])
        ]
        if HoldingPeriod.W1 not in horizons:
            raise ValueError(f"标的 {entry.instrument_id} 的融合模型未训练主积存金决策必需的 1w 持有期，禁止晋升")

    def _sync_effective_hmm_for_instrument(
        self,
        instrument_id: str,
        fusion_entry: ModelRegistryEntry | None = None,
        fusion_hmm: HMMRegimeAgent | None = None,
        fusion_hmm_id: str | None = None,
    ) -> None:
        """统一启动、晋升与回滚的 HMM 解析顺序：最新独立 HMM Champion > Fusion 父 HMM > 默认配置。"""
        canonical_id = self.products.resolve_canonical_id(instrument_id)
        aliases = self.products.resolve_alias_group(canonical_id)
        standalone_entry = self.model_registry_repo.get_champion("hmm", canonical_id, instrument_ids=aliases)

        prefer_standalone = standalone_entry is not None and (
            fusion_entry is None or fusion_hmm is None or standalone_entry.updated_at >= fusion_entry.updated_at
        )
        if prefer_standalone and standalone_entry is not None:
            loaded_hmm = self.model_registry.load_champion_hmm(canonical_id)
            if loaded_hmm is not None:
                hmm_entry, hmm_agent = loaded_hmm
                self._swap_runtime_hmm(canonical_id, hmm_agent, hmm_entry.model_id)
                return

        if fusion_hmm is not None:
            resolved_hmm_id = fusion_hmm_id
            if resolved_hmm_id is None and fusion_entry is not None:
                resolved_hmm_id = next(
                    (
                        pid
                        for pid in fusion_entry.parent_model_ids
                        if (p := self.model_registry_repo.get(pid)) is not None and p.family == "hmm"
                    ),
                    None,
                )
            self._swap_runtime_hmm(canonical_id, fusion_hmm, resolved_hmm_id)
            return

        # 切换到无父 HMM 且无独立 HMM Champion 的 Fusion 时，显式重置为默认配置
        self.instrument_hmm_ids.pop(canonical_id, None)
        if canonical_id == self._primary_instrument_id:
            self.hmm = self._default_primary_hmm
            self.features.set_hmm_agent(self._default_primary_hmm)
            if self._default_primary_hmm is not None:
                self.instrument_hmms[canonical_id] = self._default_primary_hmm
            else:
                self.instrument_hmms.pop(canonical_id, None)
        else:
            self.instrument_hmms.pop(canonical_id, None)

    def _restore_registered_champions(self, settings: Settings) -> None:
        """启动期按统一准入与后端优先级恢复注册表 Champion，跳过旧库中的 gold_unified Champion。"""
        gold_champ = self.model_registry_repo.get_champion("gold_unified", "ALL")
        if gold_champ is not None:
            logger.warning(
                "启动恢复跳过旧库中的 gold_unified Champion（%s），该产物仅用于研究与状态核对，不挂载为主预测器",
                gold_champ.model_id,
            )

        restored_fusion_by_inst: dict[str, tuple[ModelRegistryEntry, HMMRegimeAgent | None]] = {}
        if self._can_registry_manage_primary_predictor():
            bundle = self.model_registry.load_champion_bundle(self._primary_instrument_id)
            if bundle is not None:
                entry, fusion_agent, hmm_agent = bundle
                self._swap_runtime_predictor(entry.instrument_id, fusion_agent)
                restored_fusion_by_inst[self._primary_instrument_id] = (entry, hmm_agent)
                self._sync_effective_hmm_for_instrument(
                    self._primary_instrument_id,
                    fusion_entry=entry,
                    fusion_hmm=hmm_agent,
                )
            elif settings.predictor_backend == "fusion":
                raise ValueError("PREDICTOR_BACKEND=fusion 时必须配置 FUSION_MODEL_DIR 或在注册表中存在生效 Champion")

        # 先按阶段过滤枚举全部 Fusion Champion，避免被大量 Candidate 挤出
        seen_instruments: set[str] = {self._primary_instrument_id}
        for entry in self.model_registry_repo.list_champions("fusion_lgb"):
            canonical_id = self.products.resolve_canonical_id(entry.instrument_id)
            if canonical_id in seen_instruments:
                continue
            seen_instruments.add(canonical_id)
            try:
                bundle = self.model_registry.load_champion_bundle(canonical_id)
                if bundle is not None:
                    self._swap_runtime_predictor(canonical_id, bundle[1])
            except Exception as exc:
                logger.warning("启动恢复标的 %s 的 Champion 融合模型失败（%s）", entry.instrument_id, exc)
                continue
            if bundle is not None:
                loaded_entry, _, hmm_agent = bundle
                restored_fusion_by_inst[canonical_id] = (loaded_entry, hmm_agent)
                self._sync_effective_hmm_for_instrument(
                    canonical_id,
                    fusion_entry=loaded_entry,
                    fusion_hmm=hmm_agent,
                )

        # 枚举其余仅有独立 HMM Champion（无 Fusion Champion）的标的并按同一规则恢复
        seen_hmm_instruments: set[str] = set(restored_fusion_by_inst)
        for entry in self.model_registry_repo.list_champions("hmm"):
            canonical_id = self.products.resolve_canonical_id(entry.instrument_id)
            if canonical_id in seen_hmm_instruments:
                continue
            seen_hmm_instruments.add(canonical_id)
            try:
                self._sync_effective_hmm_for_instrument(canonical_id)
            except Exception as exc:
                logger.warning("启动恢复标的 %s 的 Champion HMM 模型失败（%s）", entry.instrument_id, exc)

    def _bind_fusion_bar_features(self, model: NetReturnModelProtocol) -> NetReturnModelProtocol:
        """只为清单绑定了历史 K 线口径的模型装配独立的点时特征。"""
        if not isinstance(model, FusionModelAgent) or (source := model.bar_feature_source) is None:
            return model
        hmm = None
        if source.hmm_model_id is not None:
            parent = self.model_registry_repo.get(source.hmm_model_id)
            if parent is None or parent.family != "hmm":
                raise ValueError(f"融合模型缺少训练时绑定的 HMM 底座 {source.hmm_model_id}")
            hmm = HMMRegimeAgent.load(parent.artifact_dir)
        base_models = None
        if source.base_factors is not None:
            base_models = self.base_model_selector.resolve(
                source.base_factors.timesfm_model_id, source.base_factors.kronos_model_id
            )
        return BarAlignedFusionModel(
            model,
            MarketBarRepository(self.settings.database_path),
            source,
            hmm,
            base_service=self.base_model_factors if base_models is not None else None,
            base_models=base_models,
        )

    def _load_timesfm_base(self, entry: ModelRegistryEntry) -> TimesFMAgent:
        """按注册表条目校验并构造加载 LoRA 通用底座检查点的隔离 TimesFM 实例。"""
        return BaseModelDependencies.load_timesfm_base(self.timesfm, entry)

    def _load_kronos_base(self, entry: ModelRegistryEntry) -> KronosAgent:
        """按注册表条目校验并构造加载 LoRA 通用底座检查点的隔离 Kronos 实例。"""
        return BaseModelDependencies.load_kronos_base(self.kronos, entry)

    def _swap_runtime_predictor(self, instrument_id: str, model: NetReturnModelProtocol) -> None:
        """按标的路由热切换线上预测模型；仅主积存金标的同步替换全局主预测器。"""
        canonical_id = self.products.resolve_canonical_id(instrument_id)
        model = self._bind_fusion_bar_features(model)
        self.instrument_models[canonical_id] = model
        if canonical_id == self._primary_instrument_id:
            self.model = model
            self.predictor.swap_model(model)

    def _swap_runtime_hmm(
        self,
        instrument_id: str,
        hmm_agent: HMMRegimeAgent,
        model_id: str | None = None,
    ) -> None:
        """按标的路由热切换线上因果 HMM 体制识别模型；仅主积存金标的同步至特征引擎。"""
        canonical_id = self.products.resolve_canonical_id(instrument_id)
        self.instrument_hmms[canonical_id] = hmm_agent
        if model_id is not None:
            self.instrument_hmm_ids[canonical_id] = model_id
        if canonical_id == self._primary_instrument_id:
            self.hmm = hmm_agent
            self.features.set_hmm_agent(hmm_agent)

    def _create_offline_timesfm_agent(self, checkpoint_path: str | None = None) -> TimesFMAgent:
        """为离线训练与回测构造与线上单例完全隔离的 TimesFMAgent 实例。"""
        return self.timesfm.clone_isolated(checkpoint_path=checkpoint_path)

    def _create_offline_kronos_agent(self, checkpoint_path: Path | None = None) -> KronosAgent:
        """为离线训练与回测构造与线上单例完全隔离的 KronosAgent 实例，并动态同步最新资产路径。"""
        assets = self._resolve_kronos_assets(self._kronos_repo)
        return self.kronos.clone_isolated(
            source=assets.source if assets is not None else None,
            model_path=checkpoint_path or (assets.model if assets is not None else None),
            tokenizer_path=assets.tokenizer if assets is not None else None,
        )

    @staticmethod
    def _resolve_kronos_assets(kronos_repo: KronosExperimentRepository) -> KronosActiveAssets | None:
        """动态读取已登记的 Kronos 资产路径，并在缺失时补全默认上游源码目录。"""
        return BaseModelDependencies.resolve_kronos_assets(kronos_repo)

    @classmethod
    def _build_kronos_agent(
        cls,
        settings: Settings,
        kronos_repo: KronosExperimentRepository,
        kline_loader: KLineLoader,
    ) -> KronosAgent:
        """构造 KronosAgent；支持延迟加载并在运行期动态感知 bootstrap 写入的新资产路径。"""
        assets = cls._resolve_kronos_assets(kronos_repo)
        return KronosAgent(
            is_enabled=settings.kronos_enabled,
            source=assets.source if assets is not None else None,
            model_path=assets.model if assets is not None else None,
            tokenizer_path=assets.tokenizer if assets is not None else None,
            device=settings.kronos_device,
            context_length=settings.kronos_context_length,
            kline_loader=kline_loader,
            assets_resolver=lambda: cls._resolve_kronos_assets(kronos_repo),
        )

    @staticmethod
    def _uses_timesfm_predictor(settings: Settings) -> bool:
        """判断当前配置实际启用的预测后端是否为 TimesFM 多因子模型。"""
        if settings.predictor_backend == "timesfm":
            return True
        if settings.predictor_backend != "auto":
            return False
        return (
            settings.resolved_qlib_model_dir is None
            and not settings.lightgbm_model_dir
            and settings.resolved_timesfm_model_dir is not None
        )

    @classmethod
    def _build_timesfm_agent(cls, settings: Settings) -> TimesFMAgent:
        """构造 TimesFM Agent；仅在实际启用 TimesFM 预测后端时联动产物的权重与校准参数。"""
        checkpoint = settings.timesfm_checkpoint
        context_length = settings.timesfm_context_length
        slope, intercept = 1.0, 0.0
        model_dir = settings.resolved_timesfm_model_dir
        if model_dir is not None and cls._uses_timesfm_predictor(settings):
            manifest_path = model_dir / TimesFMMultiFactorAgent.MANIFEST_NAME
            if manifest_path.is_file():
                backbone = TimesFMMultiFactorAgent.read_backbone_config(model_dir)
                if backbone["checkpoint_path"] is not None:
                    checkpoint = str(backbone["checkpoint_path"])
                if backbone["context_length"] is not None:
                    context_length = int(backbone["context_length"])
                slope = float(backbone["calibration_slope"])
                intercept = float(backbone["calibration_intercept"])
        return TimesFMAgent(
            is_enabled=settings.timesfm_enabled,
            checkpoint_path=checkpoint,
            device=settings.timesfm_device,
            context_length=context_length,
            calibration_slope=slope,
            calibration_intercept=intercept,
        )

    @staticmethod
    def _build_predictor_model(
        settings: Settings,
        timesfm_agent: TimesFMAgent | None = None,
        *,
        kronos_repo: KronosExperimentRepository | None = None,
        kronos_kline_loader: KLineLoader | None = None,
    ) -> NetReturnModelProtocol | None:
        """按 predictor_backend 与模型目录配置装配 Qlib、LightGBM、TimesFM 或 Kronos 预测模型。"""
        backend = settings.predictor_backend
        fusion_dir = settings.resolved_fusion_model_dir
        qlib_dir = settings.resolved_qlib_model_dir
        timesfm_dir = settings.resolved_timesfm_model_dir
        kronos_dir = settings.resolved_kronos_model_dir
        kronos_source = kronos_repo.upstream_source_dir if kronos_repo is not None else None
        if backend == "heuristic":
            return None
        if backend == "fusion":
            if fusion_dir is None:
                return None
            return FusionModelAgent(fusion_dir, verify_checksum=True)
        if backend == "kronos":
            if kronos_dir is None:
                raise ValueError("PREDICTOR_BACKEND=kronos 时必须配置 KRONOS_MODEL_DIR")
            return KronosAgent.from_model_dir(
                kronos_dir,
                source=kronos_source,
                device=settings.kronos_device,
                kline_loader=kronos_kline_loader,
            )
        if backend == "timesfm":
            if timesfm_dir is None:
                raise ValueError("PREDICTOR_BACKEND=timesfm 时必须配置 TIMESFM_MODEL_DIR")
            return TimesFMMultiFactorAgent(timesfm_dir, timesfm_agent=timesfm_agent)
        if backend == "qlib":
            if qlib_dir is None:
                raise ValueError("PREDICTOR_BACKEND=qlib 时必须配置 QLIB_MODEL_DIR")
            return QlibAgent(qlib_dir)
        if backend == "lightgbm":
            if not settings.lightgbm_model_dir:
                raise ValueError("PREDICTOR_BACKEND=lightgbm 时必须配置 LIGHTGBM_MODEL_DIR")
            return LightGBMAgent(settings.resolve_project_path(settings.lightgbm_model_dir))
        if fusion_dir is not None:
            return FusionModelAgent(fusion_dir, verify_checksum=True)
        if qlib_dir is not None:
            return QlibAgent(qlib_dir)
        if settings.lightgbm_model_dir:
            return LightGBMAgent(settings.resolve_project_path(settings.lightgbm_model_dir))
        if timesfm_dir is not None:
            return TimesFMMultiFactorAgent(timesfm_dir, timesfm_agent=timesfm_agent)
        if kronos_dir is not None:
            return KronosAgent.from_model_dir(
                kronos_dir,
                source=kronos_source,
                device=settings.kronos_device,
                kline_loader=kronos_kline_loader,
            )
        return None

    def _bridge_reference_quote(self, quote: ReferenceQuote) -> None:
        """将配置的 CNY/g 正常参考行情合成为仅限模拟盘使用的双边报价（标记 is_synthetic=True）。"""
        if (
            quote.product_code != self.settings.synthetic_paper_reference_product
            or quote.unit != "CNY/g"
            or quote.quality_state != DataQualityState.NORMAL
            or quote.quote_at is None
        ):
            return
        synthetic = PaperTradingService.build_synthetic_quote(
            quote,
            product_code=self.settings.default_product_code,
            spread_pct=self.settings.synthetic_paper_spread_pct,
        )
        self.quotes.save_quote(synthetic)

    @asynccontextmanager
    async def background_collection(self) -> AsyncGenerator[None, None]:
        """API 与实盘 CLI 共用启停流程，保证同一数据目录只有一个采集实例。"""
        async with AsyncExitStack() as stack:
            if (
                self.settings.live_quotes_enabled
                or self.settings.market_bars_enabled
                or self.settings.news_sync_enabled
                or self.settings.jd_holdings_sync_enabled
                or self.settings.jd_proactive_auth_enabled
                or self.settings.jd_sim_auto_trade_enabled
            ):
                self.settings.resolved_data_dir.mkdir(parents=True, exist_ok=True)
                lock_file = stack.enter_context((self.settings.resolved_data_dir / ".jd-collection.lock").open("ab"))
                try:
                    flock(lock_file, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("此 DATA_DIR 已有京东采集进程，请使用单 worker") from None
                if self.settings.live_quotes_enabled:
                    await self.live_quotes.restore_history()
            await self.jd_gold.start()
            stack.push_async_callback(self.jd_gold.stop)
            await self.live_quotes.start()
            stack.push_async_callback(self.live_quotes.stop)
            await self.market_bars.start()
            stack.push_async_callback(self.market_bars.stop)
            await self.news_sync.start()
            stack.push_async_callback(self.news_sync.stop)
            await self.jd_holdings.start()
            stack.push_async_callback(self.jd_holdings.stop)
            await self.jd_sim_trader.start()
            stack.push_async_callback(self.jd_sim_trader.stop)
            logger.info("后台采集与同步服务已全部启动")
            yield
            logger.info("后台采集与同步服务开始停止")

    @asynccontextmanager
    async def gold_unified_consumer(
        self,
        *,
        poll_interval_seconds: float = 0.25,
        lock_retry_interval_seconds: float = 0.5,
    ) -> AsyncGenerator[None, None]:
        """以独立文件排他锁托管黄金联合研究任务消费者：未持锁副本低频重试抢锁，关闭时抵抗取消直至在途训练结束。"""
        self.settings.resolved_data_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.settings.resolved_data_dir / ".gold-unified-consumer.lock"
        lock_file = lock_path.open("ab")
        stop_event = Event()
        holding_lock = False
        recovery_completed = False

        try:
            flock(lock_file, LOCK_EX | LOCK_NB)
            holding_lock = True
        except BlockingIOError:
            logger.info("此 DATA_DIR 已有黄金联合任务消费者持有排他锁，当前实例进入提交/查询及低频重试接管模式")

        if holding_lock:
            try:
                recovered = self.gold_unified_pipeline.recover_stale_jobs(current_pid=None)
                recovery_completed = True
                if recovered > 0:
                    logger.warning("黄金联合消费者启动回收遗留 running 任务数量=%d", recovered)
            except Exception:
                logger.exception("黄金联合消费者启动回收遗留任务失败，将在后台重试恢复后再领取队列")

        def _consumer_loop() -> None:
            nonlocal holding_lock, recovery_completed
            while not stop_event.is_set():
                if not holding_lock:
                    try:
                        flock(lock_file, LOCK_EX | LOCK_NB)
                        holding_lock = True
                        recovery_completed = False
                        logger.info("当前实例成功接管黄金联合任务消费者排他锁")
                    except BlockingIOError:
                        stop_event.wait(lock_retry_interval_seconds)
                        continue
                    except Exception:
                        logger.exception("黄金联合消费者抢锁重试异常")
                        stop_event.wait(lock_retry_interval_seconds)
                        continue

                if not recovery_completed or self.gold_unified_pipeline.needs_recovery:
                    try:
                        recovered_cnt = self.gold_unified_pipeline.recover_stale_jobs(current_pid=None)
                        recovery_completed = True
                        if recovered_cnt > 0:
                            logger.warning("黄金联合消费者恢复回收遗留 running 任务数量=%d", recovered_cnt)
                    except Exception:
                        recovery_completed = False
                        logger.exception("黄金联合消费者恢复遗留任务失败，暂不领取新任务并等待重试")
                        stop_event.wait(lock_retry_interval_seconds)
                        continue

                try:
                    consumed = self.gold_unified_pipeline.consume_one_queued_job()
                except Exception:
                    logger.exception("黄金联合任务消费者轮询异常")
                    stop_event.wait(poll_interval_seconds)
                    continue
                if consumed is None:
                    stop_event.wait(poll_interval_seconds)

        worker = Thread(target=_consumer_loop, name="gold-unified-consumer", daemon=True)
        worker.start()
        cancelled: BaseException | None = None
        try:
            yield
        finally:
            stop_event.set()
            while worker.is_alive():
                try:
                    await asyncio.to_thread(worker.join, 0.05)
                except asyncio.CancelledError as exc:
                    cancelled = exc
            lock_file.close()
            if cancelled is not None:
                raise cancelled

    async def close(self) -> None:
        """安全释放所有底层 HTTP 客户端。"""
        try:
            await self.jd_http.aclose()
        finally:
            try:
                self.external_bar_http.close()
            finally:
                if self.news_agent is not None:
                    await self.news_agent.close()

    def resolve_data_path(self, raw_path: str) -> Path:
        """将 HTTP 接口传入的文件或目录路径约束在 DATA_DIR 内，防止路径穿越。"""
        root = self.settings.resolved_data_dir.resolve()
        candidate = Path(raw_path)
        resolved = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("路径必须位于配置的数据目录内")
        return resolved

    def resolve_output_subdir(self, raw_path: str) -> Path:
        """将输出/导出目录约束为 DATA_DIR 下的非保留子目录，禁止写入数据根目录或内部运行目录。"""
        root = self.settings.resolved_data_dir.resolve()
        resolved = self.resolve_data_path(raw_path)
        if resolved == root:
            raise ValueError("输出目录不得指向数据根目录，请指定子目录")
        reserved = (
            (root / "jd-browser-profile").resolve(),
            (root / "references").resolve(),
            self.settings.resolved_qlib_experiment_dir.resolve(),
            self.settings.resolved_timesfm_experiment_dir.resolve(),
            self.settings.resolved_kronos_experiment_dir.resolve(),
        )
        for protected in reserved:
            if resolved == protected or resolved.is_relative_to(protected):
                raise ValueError("输出目录不得指向系统保留运行目录")
        return resolved

    def resolve_qlib_provider_path(self, raw_path: str, *, source_type: str) -> Path:
        """校验 HTTP 接口覆盖的 Qlib 数据目录路径，防止越权访问任意目录。"""
        if source_type == "external_qlib":
            ext_root = self.settings.resolved_qlib_external_provider_uri
            if ext_root is None:
                raise ValueError("未配置允许访问的外部 Qlib 数据根目录（QLIB_EXTERNAL_PROVIDER_URI）")
            allowed_root = ext_root.resolve()
            candidate = Path(raw_path)
            resolved = (allowed_root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
            if not resolved.is_relative_to(allowed_root):
                raise ValueError("外部 Qlib 数据路径必须位于 QLIB_EXTERNAL_PROVIDER_URI 目录内")
            return resolved
        return self.resolve_data_path(raw_path)

    def resolve_export_path(self, raw_path: str) -> Path:
        """校验样本导出路径：必须位于 DATA_DIR 内、以 .jsonl 结尾且不得覆盖已有文件或运行期关键文件。"""
        resolved = self.resolve_data_path(raw_path)
        if resolved.suffix.lower() != ".jsonl":
            raise ValueError("样本导出路径必须以 .jsonl 结尾")
        db_path = self.settings.database_path.resolve()
        forbidden = {
            db_path,
            Path(f"{db_path}-wal"),
            Path(f"{db_path}-shm"),
            (self.settings.resolved_data_dir.resolve() / ".jd-collection.lock"),
        }
        if resolved in forbidden:
            raise ValueError("样本导出路径不得指向数据库或锁文件")
        if resolved.exists():
            raise ValueError("样本导出目标文件已存在，请更换新文件名")
        return resolved

    def resolve_samples_input_path(self, raw_path: str) -> Path:
        """校验上游 PIT 样本输入路径：必须位于 DATA_DIR 内且以 .jsonl 结尾。"""
        resolved = self.resolve_data_path(raw_path)
        if resolved.suffix.lower() != ".jsonl":
            raise ValueError("PIT 样本路径必须以 .jsonl 结尾")
        return resolved

    def default_lightgbm_samples_export_path(self) -> Path:
        """生成位于 DATA_DIR/exports 下的唯一默认 PIT 样本导出路径。"""
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        return self.resolve_export_path(f"exports/lightgbm_samples_{stamp}_{uuid4().hex[:6]}.jsonl")

    def default_model_output_dir(self, family: Literal["lightgbm", "qlib", "timesfm", "kronos"]) -> Path:
        """生成位于 DATA_DIR/models/<family> 下的唯一默认带版本号模型导出目录。"""
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        return self.resolve_output_subdir(f"models/{family}/v{stamp}_{uuid4().hex[:6]}")

    def get_predictor_for_instrument(self, instrument_id: str) -> NetReturnModelProtocol | None:
        """按标的查询当前已路由的运行期预测模型。"""
        canonical_id = self.products.resolve_canonical_id(instrument_id)
        return self.instrument_models.get(canonical_id)

    def build_lightgbm_predictor(self, raw_model_dir: str) -> ModelPredictor:
        """校验只读模型目录边界并构造独立 LightGBM 预测器。"""
        resolved = self.resolve_data_path(raw_model_dir)
        if not (resolved / "manifest.json").is_file():
            raise ValueError(f"未在模型目录中找到有效 manifest.json：{resolved.name}")
        fee_rule = FeeRule(
            buy_fee_rate=self.settings.buy_fee_rate,
            sell_fee_rate=self.settings.sell_fee_rate,
        )
        agent = LightGBMAgent(resolved)
        return ModelPredictor(model=HorizonMappedModel.wrap_if_needed(agent), fee_rule=fee_rule)

    async def refresh_jd_after_auth(self, action_label: str) -> JDAuthStatusResponse:
        """在京东授权或续约完成后尽力同步一次持仓快照，并返回最新授权状态。"""
        try:
            await self.jd_holdings.collect_once()
        except Exception as exc:
            logger.warning("%s后首次同步持仓失败（%s）", action_label, type(exc).__name__)
        return await self.jd_gold.auth.status_summary()

    def quality_guard(self, source_id: str, product_code: str) -> DataQualityGuard:
        """按来源及产品隔离报价序列，限制缓存容量避免内存无限增长。"""
        key = (source_id, product_code)
        with self._quality_guards_lock:
            guard = self.quality_guards.get(key)
            if guard is not None:
                self.quality_guards.move_to_end(key)
                return guard
            guard = DataQualityGuard(
                max_spread_pct=self.settings.spread_anomaly_threshold,
                stale_threshold_seconds=self.settings.stale_quote_threshold_seconds,
            )
            self.quality_guards[key] = guard
            while len(self.quality_guards) > self._MAX_QUALITY_GUARDS:
                self.quality_guards.popitem(last=False)
            return guard

    @contextmanager
    def kronos_file_lock(self, name: str) -> Generator[None]:
        """获取 Kronos 跨进程任务互斥文件锁，进程退出后由操作系统释放。"""
        lock_dir = self.settings.resolved_data_dir / "kronos"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with (lock_dir / f"{name}.lock").open("ab") as handle:
            flock(handle, LOCK_EX | LOCK_NB)
            yield
