"""核心数据仓储子容器。

统一装配共享同一 SQLite 引擎的业务、行情与实验仓储，避免在 DI 根中重复构造。
"""

from src.configs.settings import Settings
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
from src.repositories.gold_unified import GoldUnifiedRepository
from src.repositories.jd_collection import JDCollectionRepository
from src.repositories.kronos_experiment import KronosExperimentRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.repositories.product import ProductRepository
from src.repositories.qlib_experiment import QlibExperimentRepository
from src.repositories.quote import QuoteRepository
from src.repositories.reference_quote import ReferenceQuoteRepository
from src.repositories.runtime_state import RuntimeStateRepository
from src.repositories.timesfm_experiment import TimesFMExperimentRepository


class CoreDataContainer:
    """集中持有全部核心 SQLite 与文件仓储实例。"""

    def __init__(self, settings: Settings) -> None:
        db_path = settings.database_path
        self.state_store = RuntimeStateRepository(db_path)
        self.products = ProductRepository(database_path=db_path)
        self.factor_store = FactorStoreRepository(db_path)
        self.model_registry_repo = ModelRegistryRepository(db_path)
        self.quotes = QuoteRepository(storage_dir=settings.resolved_data_dir, database_path=db_path)
        self.reference_quotes = ReferenceQuoteRepository(
            storage_dir=settings.resolved_data_dir / "references",
            database_path=db_path,
            import_jsonl_on_read=False,
        )
        self.market_bars = MarketBarRepository(db_path)
        self.jd_collection = JDCollectionRepository(db_path)
        self.gold_unified_repo = GoldUnifiedRepository(db_path)
        self.fusion_pipeline_search_repo = FusionPipelineSearchRepository(
            settings.resolved_data_dir / "fusion_pipeline_search"
        )
        intraday_search_dir = settings.resolved_data_dir / "fusion_pipeline_search" / "intraday"
        self.intraday_fusion_search_repo = FusionPipelineSearchRepository(
            intraday_search_dir,
            registry_dir=intraday_search_dir,
        )
        self.kronos_repo = KronosExperimentRepository(settings.resolved_kronos_experiment_dir)
        self.qlib_repo = QlibExperimentRepository(settings.resolved_qlib_experiment_dir)
        self.timesfm_repo = TimesFMExperimentRepository(settings.resolved_timesfm_experiment_dir)
