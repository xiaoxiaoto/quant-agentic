"""黄金多标的与费率规则仓储。

管理多标的（浙商积存金、上金所 Au99.99、国际黄金 XAU/USD 及存量别名 GOLD_ACCUMULATION）
的交易规则、费率参数与可选 SQLite 持久化版本。
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from sqlalchemy import desc, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from src.commons.logging import LogManager
from src.contracts.domains.product import (
    FeeRule,
    InterestRule,
    ProductConfig,
    SessionConfig,
    TradeRule,
)
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.database import InstrumentRecord, SQLiteDatabase

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class ProductRepository:
    """多标的规则与费率参数仓储。"""

    _ALIASES: ClassVar[dict[str, str]] = {
        "GOLD_ACCUMULATION": "CZBANK_GOLD",
    }

    def __init__(
        self,
        database_path: str | Path | None = None,
        *,
        read_only: bool = False,
        strict_persisted: bool = False,
    ) -> None:
        self._configs: dict[str, ProductConfig] = {}
        self._persisted_ids: set[str] = set()
        self._strict_persisted = strict_persisted
        if database_path is not None:
            self._engine = (
                SQLiteDatabase.create_readonly_engine_for_path(database_path)
                if read_only
                else SQLiteDatabase.create_engine_for_path(database_path)
            )
        else:
            self._engine = None
        if not strict_persisted:
            self._init_defaults()
        if self._engine is not None:
            self._load_persisted()

    def _init_defaults(self) -> None:
        """初始化默认多标的与存量兼容配置。"""
        czbank = ProductConfig(
            instrument_id="CZBANK_GOLD",
            config_version="v4.2_default",
            venue="CZBANK_OTC",
            currency="CNY",
            unit="g",
            allow_short=False,
            execution_enabled=False,
            active_decision_freqs=("15m", "60m"),
            primary_horizons=(HoldingPeriod.H4, HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1),
            trade_rule=TradeRule(buy_min_grams=1.0, sell_min_grams=1.0, liquidate_all_if_le_1g=True),
            fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
            interest_rule=InterestRule(annual_rate=0.0002, backtest_rate=0.0),
            session_config=SessionConfig(timezone="Asia/Shanghai"),
        )
        legacy = czbank.model_copy(update={"instrument_id": "GOLD_ACCUMULATION", "config_version": "1.0.0"})
        sge = ProductConfig(
            instrument_id="SGE_AU9999",
            config_version="v4.2_default",
            venue="SGE",
            currency="CNY",
            unit="g",
            allow_short=False,
            execution_enabled=False,
            active_decision_freqs=("15m", "60m"),
            primary_horizons=(HoldingPeriod.H1, HoldingPeriod.H4, HoldingPeriod.D1),
            trade_rule=TradeRule(buy_min_grams=10.0, sell_min_grams=10.0, liquidate_all_if_le_1g=False),
            fee_rule=FeeRule(buy_fee_rate=0.0005, sell_fee_rate=0.0005),
            interest_rule=InterestRule(annual_rate=0.0, backtest_rate=0.0),
            session_config=SessionConfig(timezone="Asia/Shanghai"),
        )
        xauusd = ProductConfig(
            instrument_id="XAUUSD",
            config_version="v4.2_default",
            venue="INTL_SPOT_PROXY",
            currency="USD",
            unit="oz",
            allow_short=False,
            execution_enabled=False,
            active_decision_freqs=("15m", "60m"),
            primary_horizons=(HoldingPeriod.H1, HoldingPeriod.H4, HoldingPeriod.D1),
            trade_rule=TradeRule(buy_min_grams=0.01, sell_min_grams=0.01, liquidate_all_if_le_1g=False),
            fee_rule=FeeRule(buy_fee_rate=0.0002, sell_fee_rate=0.0002),
            interest_rule=InterestRule(annual_rate=0.0, backtest_rate=0.0),
            session_config=SessionConfig(timezone="UTC"),
        )
        for cfg in (legacy, czbank, sge, xauusd):
            self._configs[cfg.instrument_id] = cfg

    def _load_persisted(self) -> None:
        """从 SQLite 加载最新持久化的标的配置版本。"""
        if self._engine is None:
            return
        with Session(self._engine) as session:
            rows = (
                session.execute(select(InstrumentRecord).order_by(desc(InstrumentRecord.updated_at_utc)))
                .scalars()
                .all()
            )
        seen: set[str] = set()
        for row in rows:
            if row.instrument_id in seen:
                continue
            seen.add(row.instrument_id)
            raw_obj = json.loads(row.raw_json)
            if not isinstance(raw_obj, dict):
                raise ValueError(f"冻结产品规则损坏（{row.instrument_id}）：raw_json 必须为 JSON 对象")
            if self._strict_persisted:
                missing_fields: list[str] = []
                fee_obj = raw_obj.get("fee_rule")
                if not isinstance(fee_obj, dict):
                    missing_fields.append("fee_rule")
                else:
                    for key in ("buy_fee_rate", "sell_fee_rate", "rule_version"):
                        if key not in fee_obj:
                            missing_fields.append(f"fee_rule.{key}")
                trade_obj = raw_obj.get("trade_rule")
                if not isinstance(trade_obj, dict):
                    missing_fields.append("trade_rule")
                else:
                    for key in (
                        "buy_min_grams",
                        "sell_min_grams",
                        "liquidate_all_if_le_1g",
                        "gram_precision",
                        "rule_version",
                    ):
                        if key not in trade_obj:
                            missing_fields.append(f"trade_rule.{key}")
                sess_obj = raw_obj.get("session_config")
                if not isinstance(sess_obj, dict):
                    missing_fields.append("session_config")
                else:
                    for key in (
                        "timezone",
                        "week_open_day",
                        "week_open_hour",
                        "week_open_minute",
                        "week_close_day",
                        "week_close_hour",
                        "week_close_minute",
                        "rule_version",
                    ):
                        if key not in sess_obj:
                            missing_fields.append(f"session_config.{key}")
                if missing_fields:
                    raise ValueError(
                        f"冻结产品规则不完整（{row.instrument_id}）：缺少显式冻结字段 {', '.join(missing_fields)}"
                    )
            cfg = ProductConfig.model_validate(raw_obj)
            if cfg.instrument_id != row.instrument_id:
                raise ValueError(
                    f"冻结产品规则行与载荷标的不一致（row={row.instrument_id} != json={cfg.instrument_id}）"
                )
            if self._strict_persisted:
                conflicts: list[str] = []
                if cfg.config_version != row.config_version:
                    conflicts.append(f"config_version({row.config_version}!={cfg.config_version})")
                if cfg.venue != row.venue:
                    conflicts.append(f"venue({row.venue}!={cfg.venue})")
                if cfg.currency != row.currency:
                    conflicts.append(f"currency({row.currency}!={cfg.currency})")
                if cfg.unit != row.unit:
                    conflicts.append(f"unit({row.unit}!={cfg.unit})")
                if conflicts:
                    raise ValueError(f"冻结产品规则行与载荷元数据冲突（{row.instrument_id}）：{', '.join(conflicts)}")
            self._configs[row.instrument_id] = cfg
            self._persisted_ids.add(row.instrument_id)

    def has_database(self) -> bool:
        """返回仓储是否绑定了 SQLite 持久化后端。"""
        return self._engine is not None

    def has_persisted_config(self, instrument_id: str) -> bool:
        """检查指定标的是否在 SQLite instruments 表中存在已持久化的冻结产品规则。"""
        if instrument_id in self._persisted_ids:
            return True
        canonical = self.resolve_canonical_id(instrument_id)
        return canonical in self._persisted_ids

    def resolve_canonical_id(self, instrument_id: str) -> str:
        """将存量别名归一化为标准多标的编码（未命中原样返回）。"""
        return self._ALIASES.get(instrument_id, instrument_id)

    def resolve_alias_group(self, instrument_id: str) -> tuple[str, ...]:
        """返回规范标的编码及其全部历史别名，用于兼容旧库注册记录查询与切换。"""
        canonical = self.resolve_canonical_id(instrument_id)
        aliases = [alias for alias, target in self._ALIASES.items() if target == canonical]
        return tuple(dict.fromkeys([canonical, *aliases, instrument_id]))

    def get_product_config(self, instrument_id: str = "GOLD_ACCUMULATION") -> ProductConfig | None:
        """获取指定产品代码的当前生效配置。"""
        if instrument_id in self._configs:
            return self._configs[instrument_id]
        canonical = self.resolve_canonical_id(instrument_id)
        return self._configs.get(canonical)

    def register_product_config(self, config: ProductConfig) -> None:
        """注册或更新产品配置版本并按需持久化至 SQLite。"""
        self._configs[config.instrument_id] = config
        if self._engine is None:
            return
        self._persisted_ids.add(config.instrument_id)
        now_utc = datetime.now(UTC).isoformat()
        raw_json = json.dumps(config.model_dump(mode="json"), ensure_ascii=False)
        stmt = insert(InstrumentRecord).values(
            instrument_id=config.instrument_id,
            config_version=config.config_version,
            venue=config.venue,
            currency=config.currency,
            unit=config.unit,
            execution_enabled=config.execution_enabled,
            raw_json=raw_json,
            updated_at_utc=now_utc,
        )
        with SQLiteDatabase.write_session(self._engine) as session:
            session.execute(
                stmt.on_conflict_do_update(
                    index_elements=[InstrumentRecord.instrument_id, InstrumentRecord.config_version],
                    set_={
                        "venue": stmt.excluded.venue,
                        "currency": stmt.excluded.currency,
                        "unit": stmt.excluded.unit,
                        "execution_enabled": stmt.excluded.execution_enabled,
                        "raw_json": stmt.excluded.raw_json,
                        "updated_at_utc": stmt.excluded.updated_at_utc,
                    },
                )
            )

    def list_products(self) -> list[str]:
        """返回所有已注册产品代码列表。"""
        return list(self._configs.keys())
