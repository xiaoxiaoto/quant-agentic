"""统一 SQLite（WAL 模式）数据库引擎与核心业务 ORM 表定义。

集中管理行情采集表与运行时状态规范表：
- quotes：银行/合成双边 PIT 行情表
- reference_quotes：多品种实时参考行情采集表
- ledger_orders：影子账本成交订单表（按 scope 区分实盘辅助与本地模拟盘）
- ledger_meta：影子账本初始化元数据表
- alerts：实盘合规交易提醒表
- batch_instructions：非交易时段批量挂单指令表
- control_state：风控状态、人工急停与信号冷却时间表
- news_events：新闻风控事件表
- macro_events：宏观日程锁定事件表
- reconciliation_reports：对账报告审计表
- kline_bars / time_sharing_points：多周期 K 线与分时数据采集表
- jd_news_articles / jd_collection_checkpoints / jd_news_flash_scan / jd_collection_snapshots：京东资讯与持仓快照采集表
"""

import asyncio
import os
import sqlite3
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import RLock
from typing import ClassVar
from urllib.parse import quote as url_quote

from sqlalchemy import (
    URL,
    Boolean,
    Connection,
    Engine,
    Float,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool

from src.commons.logging import LogManager
from src.contracts.exceptions import StorageError

logger = LogManager.get_logger(__name__)


class QuantBase(DeclarativeBase):
    """quant-agentic SQLite 业务与采集表声明式基类。"""


class QuoteRecord(QuantBase):
    """银行/模拟双边 PIT 行情表。"""

    __tablename__ = "quotes"
    __table_args__ = (
        Index("ix_quotes_product_pit", "product_code", "quality_state", "pit_cutoff_utc", "quote_at_utc"),
        Index("ix_quotes_product_source_time", "product_code", "source_id", "quote_at_utc"),
        Index(
            "ix_quotes_product_quality_time_id",
            "product_code",
            "quality_state",
            "quote_at_utc",
            "id",
            "pit_cutoff_utc",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    quote_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    source_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    product_code: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    bid_price: Mapped[float] = mapped_column(Float, nullable=False)
    ask_price: Mapped[float] = mapped_column(Float, nullable=False)
    quote_at_utc: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    received_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    available_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    pit_cutoff_utc: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    is_tradable: Mapped[bool] = mapped_column(Boolean, nullable=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    response_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    record_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    quality_state: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class ReferenceQuoteRecord(QuantBase):
    """多品种实时参考行情采集表。"""

    __tablename__ = "reference_quotes"
    __table_args__ = (
        Index("ix_ref_quotes_product_id", "product_code", "id"),
        Index("ix_ref_quotes_product_received_id", "product_code", "received_at_utc", "id"),
        Index(
            "ix_ref_quotes_product_valid_received_id",
            "product_code",
            "received_at_utc",
            "id",
            sqlite_where=text("quote_at_utc IS NOT NULL AND quality_state = 'NORMAL'"),
        ),
        Index("ix_ref_quotes_product_hash", "product_code", "record_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    quote_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    source_id: Mapped[str] = mapped_column(Text, nullable=False)
    product_code: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    unit: Mapped[str] = mapped_column(Text, nullable=False)
    price_side: Mapped[str] = mapped_column(Text, nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    quote_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    received_at_utc: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    available_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_tradable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    quality_state: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    payload_hash: Mapped[str] = mapped_column(Text, nullable=False)
    record_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class ReferenceQuoteImportRecord(QuantBase):
    """持久化旧行情日志已经导入的文件版本。"""

    __tablename__ = "reference_quote_imports"

    filename: Mapped[str] = mapped_column(Text, primary_key=True)
    mtime_ns: Mapped[int] = mapped_column(Integer)


class KLineBarRecord(QuantBase):
    """多周期 K 线行情采集表（保留每个时间点最新视图）。"""

    __tablename__ = "market_kline_bars"
    __table_args__ = (
        UniqueConstraint("product_code", "interval", "source", "bar_time_utc", name="uq_market_kline_bar"),
        Index("ix_market_kline_product_interval_time", "product_code", "interval", "bar_time_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_code: Mapped[str] = mapped_column(Text, nullable=False)
    interval: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    bar_time_utc: Mapped[str] = mapped_column(Text, nullable=False)
    trade_date: Mapped[str] = mapped_column(Text, nullable=False)
    open_price: Mapped[float] = mapped_column(Float, nullable=False)
    high_price: Mapped[float] = mapped_column(Float, nullable=False)
    low_price: Mapped[float] = mapped_column(Float, nullable=False)
    close_price: Mapped[float] = mapped_column(Float, nullable=False)
    pre_close: Mapped[float | None] = mapped_column(Float, nullable=True)
    volume: Mapped[float | None] = mapped_column(Float, nullable=True)
    turnover: Mapped[float | None] = mapped_column(Float, nullable=True)
    collected_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    available_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    origin_source: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class KLineBarRevisionRecord(QuantBase):
    """多周期 K 线修订历史表（只增不改，用于按任意历史截止时点精确复现当时可见版本）。"""

    __tablename__ = "market_kline_bar_revisions"
    __table_args__ = (
        Index(
            "ix_market_kline_rev_lookup",
            "product_code",
            "interval",
            "bar_time_utc",
            "effective_available_at_utc",
            "id",
        ),
        Index(
            "ix_market_kline_rev_key",
            "product_code",
            "interval",
            "source",
            "bar_time_utc",
            "id",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_code: Mapped[str] = mapped_column(Text, nullable=False)
    interval: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    bar_time_utc: Mapped[str] = mapped_column(Text, nullable=False)
    effective_available_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    collected_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    available_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    close_price: Mapped[float] = mapped_column(Float, nullable=False)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class TimeSharingRecord(QuantBase):
    """分时走势点位采集表。"""

    __tablename__ = "market_time_sharing"
    __table_args__ = (
        UniqueConstraint("product_code", "granularity", "source", "trade_time_utc", name="uq_market_time_sharing"),
        Index("ix_market_timesharing_product_gran_time", "product_code", "granularity", "trade_time_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_code: Mapped[str] = mapped_column(Text, nullable=False)
    granularity: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    trade_time_utc: Mapped[str] = mapped_column(Text, nullable=False)
    show_time: Mapped[str] = mapped_column(Text, nullable=False)
    last_price: Mapped[float] = mapped_column(Float, nullable=False)
    pre_close: Mapped[float | None] = mapped_column(Float, nullable=True)
    change_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    trade_volume: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_volume: Mapped[float | None] = mapped_column(Float, nullable=True)
    turnover: Mapped[float | None] = mapped_column(Float, nullable=True)
    collected_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class LedgerOrderRecord(QuantBase):
    """影子账本成交订单明细表。"""

    __tablename__ = "ledger_orders"
    __table_args__ = (
        Index("ix_ledger_orders_scope_seq", "scope", "seq"),
        Index("ix_ledger_orders_scope_instrument_seq", "scope", "instrument_id", "seq"),
    )

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(Text, nullable=False, default="live", server_default="live")
    instrument_id: Mapped[str] = mapped_column(
        Text, nullable=False, default="GOLD_ACCUMULATION", server_default="GOLD_ACCUMULATION"
    )
    client_order_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    bank_order_id: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    order_type: Mapped[str] = mapped_column(Text, nullable=False)
    direction: Mapped[str] = mapped_column(Text, nullable=False)
    requested_grams: Mapped[float] = mapped_column(Float, nullable=False)
    filled_grams: Mapped[float | None] = mapped_column(Float, nullable=True)
    execution_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    fee: Mapped[float | None] = mapped_column(Float, nullable=True)
    state: Mapped[str] = mapped_column(Text, nullable=False)
    bank_event_at: Mapped[str | None] = mapped_column(Text, nullable=True)
    received_at: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class LedgerMetaRecord(QuantBase):
    """影子账本初始化元数据表（初始资金、生息补齐克重、银行成本锚点与锚定订单水位），与订单快照同事务提交。"""

    __tablename__ = "ledger_meta"

    scope: Mapped[str] = mapped_column(Text, primary_key=True)
    initial_cash: Mapped[str] = mapped_column(Text, nullable=False)
    interest_adjust_g: Mapped[str] = mapped_column(Text, nullable=False)
    cost_basis_anchor: Mapped[str | None] = mapped_column(Text, nullable=True)
    anchor_order_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class AlertRecord(QuantBase):
    """实盘合规交易提醒表。"""

    __tablename__ = "alerts"

    alert_id: Mapped[str] = mapped_column(Text, primary_key=True)
    decision_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    created_at: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    expires_at: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class BatchInstructionRecord(QuantBase):
    """非交易时段次开盘批量挂单指令表。"""

    __tablename__ = "batch_instructions"

    instruction_id: Mapped[str] = mapped_column(Text, primary_key=True)
    direction: Mapped[str] = mapped_column(Text, nullable=False)
    target_open: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class ControlStateRecord(QuantBase):
    """风控状态、人工急停开关与冷却时间表。"""

    __tablename__ = "control_state"

    scope: Mapped[str] = mapped_column(Text, primary_key=True)
    risk_state: Mapped[str] = mapped_column(Text, nullable=False)
    kill_switch_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_signal_at: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class NewsEventRecord(QuantBase):
    """新闻风控事件持久化表。"""

    __tablename__ = "news_events"

    event_id: Mapped[str] = mapped_column(Text, primary_key=True)
    published_at: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    available_at: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    severity: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class MacroEventRecord(QuantBase):
    """宏观日程锁定事件持久化表。"""

    __tablename__ = "macro_events"

    event_id: Mapped[str] = mapped_column(Text, primary_key=True)
    scheduled_at: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class ReconciliationReportRecord(QuantBase):
    """银行流水与资产快照对账报告审计表。"""

    __tablename__ = "reconciliation_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    as_of: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    matched: Mapped[bool] = mapped_column(Boolean, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)


class JDNewsArticleRecord(QuantBase):
    """京东资讯、快讯与早报原文采集表。"""

    __tablename__ = "jd_news_articles"
    __table_args__ = (
        Index("ix_jd_news_channel_published", "channel", "published_at"),
        Index("ix_jd_news_processed_attempt_pub", "processed", "attempted_at", "published_at"),
    )

    article_id: Mapped[str] = mapped_column(Text, primary_key=True)
    channel: Mapped[str] = mapped_column(Text)
    published_at: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    raw_json: Mapped[str] = mapped_column(Text)
    processed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    attempted_at: Mapped[str | None] = mapped_column(Text)


class JDCollectionCheckpointRecord(QuantBase):
    """京东资讯频道扫描进度检查点表。"""

    __tablename__ = "jd_collection_checkpoints"

    channel: Mapped[str] = mapped_column(Text, primary_key=True)
    article_id: Mapped[str] = mapped_column(Text)


class JDFlashScanRecord(QuantBase):
    """京东快讯分页扫描断点游标表。"""

    __tablename__ = "jd_news_flash_scan"

    id: Mapped[int] = mapped_column(primary_key=True)
    head: Mapped[str] = mapped_column(Text)
    cursor: Mapped[str] = mapped_column(Text)


class JDSnapshotRecord(QuantBase):
    """京东持仓与汇率增量快照表。"""

    __tablename__ = "jd_collection_snapshots"
    __table_args__ = (Index("ix_jd_snapshots_scope_id", "scope", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(Text)
    raw_json: Mapped[str] = mapped_column(Text)
    collected_at: Mapped[str] = mapped_column(Text)
    checked_at: Mapped[str] = mapped_column(Text)


class InstrumentRecord(QuantBase):
    """多标的与版本化交易规则注册表。"""

    __tablename__ = "instruments"
    __table_args__ = (
        UniqueConstraint("instrument_id", "config_version", name="uq_instrument_version"),
        Index("ix_instruments_id_updated", "instrument_id", "updated_at_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    instrument_id: Mapped[str] = mapped_column(Text, nullable=False)
    config_version: Mapped[str] = mapped_column(Text, nullable=False)
    venue: Mapped[str] = mapped_column(Text, nullable=False)
    currency: Mapped[str] = mapped_column(Text, nullable=False)
    unit: Mapped[str] = mapped_column(Text, nullable=False)
    execution_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    raw_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at_utc: Mapped[str] = mapped_column(Text, nullable=False)


class FactorSnapshotRecord(QuantBase):
    """统一 PIT 因子快照宽行表（兼顾离线 OOF 训练与线上查询）。"""

    __tablename__ = "factor_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "instrument_id",
            "bar_freq",
            "as_of_utc",
            "horizon",
            "model_version",
            "is_oof",
            name="uq_factor_snapshot_key",
        ),
        Index("ix_factor_snapshots_pit", "instrument_id", "bar_freq", "horizon", "is_oof", "available_at_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    instrument_id: Mapped[str] = mapped_column(Text, nullable=False)
    bar_freq: Mapped[str] = mapped_column(Text, nullable=False)
    as_of_utc: Mapped[str] = mapped_column(Text, nullable=False)
    available_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    horizon: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    is_oof: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    quality_flag: Mapped[str] = mapped_column(Text, nullable=False, default="NORMAL")
    factors_json: Mapped[str] = mapped_column(Text, nullable=False)
    label_net_return: Mapped[float | None] = mapped_column(Float, nullable=True)
    label_available_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)


class ModelRegistryRecord(QuantBase):
    """统一模型注册、底座血缘、校验和与准入阶段表。"""

    __tablename__ = "model_registry"
    __table_args__ = (
        Index("ix_model_registry_family_inst_stage", "family", "instrument_id", "stage"),
        Index("ix_model_registry_updated", "updated_at_utc"),
    )

    model_id: Mapped[str] = mapped_column(Text, primary_key=True)
    family: Mapped[str] = mapped_column(Text, nullable=False)
    instrument_id: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_dir: Mapped[str] = mapped_column(Text, nullable=False)
    checksum_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    parent_model_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    data_cutoff_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    calibrated_until_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    stage: Mapped[str] = mapped_column(Text, nullable=False, default="candidate")
    created_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at_utc: Mapped[str] = mapped_column(Text, nullable=False)


class PositionStateRecordORM(QuantBase):
    """按标的持久化的统一持仓状态机表。"""

    __tablename__ = "position_state_machines"

    instrument_id: Mapped[str] = mapped_column(Text, primary_key=True)
    state: Mapped[str] = mapped_column(Text, nullable=False)
    source_freq: Mapped[str | None] = mapped_column(Text, nullable=True)
    entry_horizon: Mapped[str | None] = mapped_column(Text, nullable=True)
    entry_reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cooldown_until_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at_utc: Mapped[str] = mapped_column(Text, nullable=False)


class ExperimentRunRecord(QuantBase):
    """离线消融实验（E00-E11）与滚动验证记录表。"""

    __tablename__ = "experiment_runs"
    __table_args__ = (
        Index("ix_experiment_runs_code_inst_created", "experiment_code", "instrument_id", "created_at_utc"),
    )

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    experiment_code: Mapped[str] = mapped_column(Text, nullable=False)
    backend: Mapped[str] = mapped_column(Text, nullable=False)
    instrument_id: Mapped[str] = mapped_column(Text, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at_utc: Mapped[str] = mapped_column(Text, nullable=False)


class UnifiedLabelRecordORM(QuantBase):
    """与特征快照物理分离的多期限黄金独立标签表。"""

    __tablename__ = "unified_labels"
    __table_args__ = (
        UniqueConstraint(
            "instrument_id",
            "decision_at_utc",
            "horizon",
            "label_version",
            name="uq_unified_label_key",
        ),
        Index("ix_unified_labels_pit_mature", "instrument_id", "horizon", "label_version", "label_mature_at_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    instrument_id: Mapped[str] = mapped_column(Text, nullable=False)
    decision_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    horizon: Mapped[str] = mapped_column(Text, nullable=False)
    label_version: Mapped[str] = mapped_column(Text, nullable=False)
    label_kind: Mapped[str] = mapped_column(Text, nullable=False, default="reference_return")
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    net_return: Mapped[float | None] = mapped_column(Float, nullable=True)
    downside_risk: Mapped[float | None] = mapped_column(Float, nullable=True)
    entry_price_kind: Mapped[str] = mapped_column(Text, nullable=False, default="close")
    exit_price_kind: Mapped[str] = mapped_column(Text, nullable=False, default="close")
    label_mature_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    valid: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    invalid_reason: Mapped[str | None] = mapped_column(Text, nullable=True)


class TrainingJobRecordORM(QuantBase):
    """单并发独立子进程研究训练任务状态表。"""

    __tablename__ = "training_jobs"
    __table_args__ = (Index("ix_training_jobs_status_created", "status", "created_at_utc"),)

    job_id: Mapped[str] = mapped_column(Text, primary_key=True)
    job_type: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued")
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    request_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    artifact_dir: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at_utc: Mapped[str] = mapped_column(Text, nullable=False)


@LogManager.trace_class(exclude=("write_session",))
class SQLiteDatabase:
    """统一创建并配置启用 WAL 模式的 SQLite 数据库引擎。"""

    _INIT_LOCK: ClassVar[RLock] = RLock()
    _SCHEMA_VERSION: ClassVar[int] = 3
    _ENGINE_CACHE: ClassVar[dict[Path, tuple[tuple[int, int], Engine]]] = {}
    _SCHEMA_INITIALIZED: ClassVar[set[tuple[Path, int, int]]] = set()

    @staticmethod
    def _configure_connection(connection: sqlite3.Connection, _record: object) -> None:
        """建立连接时统一启用同步模式、忙等待超时、外键约束与安全删除。"""
        connection.execute("PRAGMA synchronous = NORMAL").close()
        connection.execute("PRAGMA busy_timeout = 15000").close()
        connection.execute("PRAGMA foreign_keys = ON").close()
        connection.execute("PRAGMA secure_delete = ON").close()

    @staticmethod
    def _file_identity(path: Path) -> tuple[int, int]:
        """返回数据库文件的 (st_dev, st_ino) 标识，用于检测测试或运维重建同名文件。"""
        st = path.stat()
        return (st.st_dev, st.st_ino)

    @classmethod
    def _migrate_to_v1(cls, conn: Connection) -> None:
        """第 1 版幂等迁移：补齐历史库新增标量列与复合/部分索引。"""
        cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(market_kline_bars)").fetchall()}
        ledger_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(ledger_orders)").fetchall()}
        factor_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(factor_snapshots)").fetchall()}
        if "available_at_utc" not in cols:
            conn.exec_driver_sql("ALTER TABLE market_kline_bars ADD COLUMN available_at_utc TEXT")
        if "origin_source" not in cols:
            conn.exec_driver_sql("ALTER TABLE market_kline_bars ADD COLUMN origin_source TEXT")
        if "label_net_return" not in factor_cols:
            conn.exec_driver_sql("ALTER TABLE factor_snapshots ADD COLUMN label_net_return REAL")
        if "label_available_at_utc" not in factor_cols:
            conn.exec_driver_sql("ALTER TABLE factor_snapshots ADD COLUMN label_available_at_utc TEXT")
        if "scope" not in ledger_cols:
            conn.exec_driver_sql("ALTER TABLE ledger_orders ADD COLUMN scope TEXT NOT NULL DEFAULT 'live'")
            conn.exec_driver_sql(
                "UPDATE ledger_orders SET scope = 'paper' WHERE client_order_id LIKE 'paper\\_%' ESCAPE '\\'"
            )
        if "instrument_id" not in ledger_cols:
            conn.exec_driver_sql(
                "ALTER TABLE ledger_orders ADD COLUMN instrument_id TEXT NOT NULL DEFAULT 'GOLD_ACCUMULATION'"
            )
        conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_ledger_orders_scope_seq ON ledger_orders (scope, seq)")
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_ledger_orders_scope_instrument_seq "
            "ON ledger_orders (scope, instrument_id, seq)"
        )
        conn.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_ref_quotes_product_valid_received_id "
            "ON reference_quotes (product_code, received_at_utc, id) "
            "WHERE quote_at_utc IS NOT NULL AND quality_state = 'NORMAL'"
        )

    @classmethod
    def _migrate_to_v2(cls, conn: Connection) -> None:
        """第 2 版幂等迁移：为账本元数据表补齐银行成本均价锚点列。"""
        ledger_meta_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(ledger_meta)").fetchall()}
        if "cost_basis_anchor" not in ledger_meta_cols:
            conn.exec_driver_sql("ALTER TABLE ledger_meta ADD COLUMN cost_basis_anchor TEXT")

    @classmethod
    def _migrate_to_v3(cls, conn: Connection) -> None:
        """第 3 版幂等迁移：为账本元数据表补齐成本与生息锚定订单水位列。"""
        ledger_meta_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(ledger_meta)").fetchall()}
        if "anchor_order_id" not in ledger_meta_cols:
            conn.exec_driver_sql("ALTER TABLE ledger_meta ADD COLUMN anchor_order_id TEXT")

    @classmethod
    def _migrate_schema(cls, engine: Engine) -> None:
        """基于 SQLite PRAGMA user_version 按版本号有序、原子执行增量结构迁移。"""
        with engine.connect() as conn:
            current_version = int(conn.exec_driver_sql("PRAGMA user_version").scalar() or 0)
        if current_version >= cls._SCHEMA_VERSION:
            return
        migrations: tuple[tuple[int, Callable[[Connection], None]], ...] = (
            (1, cls._migrate_to_v1),
            (2, cls._migrate_to_v2),
            (3, cls._migrate_to_v3),
        )
        logger.info("检测到 SQLite 结构版本 %d < %d，开始执行有序增量迁移", current_version, cls._SCHEMA_VERSION)
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                locked_version = int(conn.exec_driver_sql("PRAGMA user_version").scalar() or 0)
                for target_version, step in migrations:
                    if locked_version < target_version:
                        step(conn)
                        conn.exec_driver_sql(f"PRAGMA user_version = {target_version}")
                        locked_version = target_version
                conn.exec_driver_sql("COMMIT")
            except BaseException:
                with suppress(Exception):
                    conn.exec_driver_sql("ROLLBACK")
                raise

    @classmethod
    def _build_wal_engine_unlocked(
        cls,
        db_path: Path,
        identity: tuple[int, int],
        *,
        hide_parameters: bool,
    ) -> Engine:
        """在持有 _INIT_LOCK 的前提下构建并缓存 WAL 模式 SQLite 引擎。"""
        engine = create_engine(
            URL.create("sqlite", database=str(db_path)),
            connect_args={"timeout": 15},
            poolclass=NullPool,
            hide_parameters=hide_parameters,
        )
        event.listen(engine, "connect", cls._configure_connection)
        with engine.begin() as connection:
            connection.exec_driver_sql("PRAGMA journal_mode = WAL")
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                with suppress(OSError):
                    sidecar.chmod(0o600)
        cls._ENGINE_CACHE[db_path] = (identity, engine)
        return engine

    @classmethod
    def _get_or_create_wal_engine_unlocked(
        cls,
        path: str | Path,
        *,
        hide_parameters: bool,
    ) -> tuple[Path, tuple[int, int], Engine]:
        """在持有 _INIT_LOCK 的前提下按路径与 inode 复用或重建共享 WAL 引擎。"""
        db_path = cls.prepare_sqlite_file(path).resolve()
        identity = cls._file_identity(db_path)
        cached = cls._ENGINE_CACHE.get(db_path)
        if cached is not None:
            cached_id, cached_engine = cached
            if cached_id == identity and (not hide_parameters or cached_engine.hide_parameters):
                return db_path, identity, cached_engine
            cached_engine.dispose()
            cls._ENGINE_CACHE.pop(db_path, None)
            cls._SCHEMA_INITIALIZED.discard((db_path, cached_id[0], cached_id[1]))
        engine = cls._build_wal_engine_unlocked(db_path, identity, hide_parameters=hide_parameters)
        return db_path, identity, engine

    @classmethod
    def prepare_sqlite_file(cls, path: str | Path) -> Path:
        """创建受限权限（0o700 目录 / 0o600 文件）的 SQLite 数据库文件及 WAL 侧文件。"""
        db_path = Path(path)
        db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with suppress(OSError):
            db_path.parent.chmod(0o700)
        fd = os.open(db_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        db_path.chmod(0o600)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                with suppress(OSError):
                    sidecar.chmod(0o600)
        return db_path

    @classmethod
    def create_wal_engine(cls, path: str | Path, *, hide_parameters: bool = True) -> Engine:
        """创建或复用启用 WAL 与受限权限的共享 SQLite 引擎（按文件路径与 inode 缓存）。"""
        with cls._INIT_LOCK:
            _db_path, _identity, engine = cls._get_or_create_wal_engine_unlocked(
                path,
                hide_parameters=hide_parameters,
            )
            return engine

    @classmethod
    @contextmanager
    def write_session(cls, engine: Engine) -> Generator[Session]:
        """以 BEGIN IMMEDIATE 开启 SQLite 写事务，避免 WAL 模式下 DEFERRED 升级绕过 busy_timeout。"""
        try:
            with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                conn.exec_driver_sql("BEGIN IMMEDIATE")
                session = Session(bind=conn, autoflush=False)
                try:
                    yield session
                    session.flush()
                    conn.exec_driver_sql("COMMIT")
                except BaseException:
                    with suppress(Exception):
                        conn.exec_driver_sql("ROLLBACK")
                    raise
                finally:
                    session.close()
        except SQLAlchemyError as exc:
            logger.exception("SQLite 写事务执行失败 error_type=%s", type(exc).__name__)
            raise StorageError("SQLite 写事务执行失败") from exc

    @staticmethod
    async def run_shielded_write[T, **P](operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """在协程被取消时等待在途 SQLite 写线程完成收尾，避免提前脱离或重复取消中断。"""
        task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            if not task.cancelled():
                task.exception()
            raise asyncio.CancelledError
        return task.result()

    @classmethod
    def get_schema_version(cls, engine: Engine) -> int:
        """读取 SQLite 当前 PRAGMA user_version 结构版本号。"""
        with engine.connect() as conn:
            return int(conn.exec_driver_sql("PRAGMA user_version").scalar() or 0)

    @classmethod
    def schema_lock(cls) -> RLock:
        """返回用于串行化 SQLite 建表与结构迁移的进程内可重入互斥锁。"""
        return cls._INIT_LOCK

    @classmethod
    def clear_engine_cache(cls) -> None:
        """释放并清空进程内缓存的共享 SQLite 引擎，供测试隔离或停机收尾调用。"""
        with cls._INIT_LOCK:
            for _identity, engine in cls._ENGINE_CACHE.values():
                engine.dispose()
            cls._ENGINE_CACHE.clear()
            cls._SCHEMA_INITIALIZED.clear()

    @classmethod
    def create_readonly_engine_for_path(cls, path: str | Path, *, hide_parameters: bool = True) -> Engine:
        """以严格只读模式打开已 checkpoint 的独立 SQLite 快照，不建目录、不建表、不改权限、不写 WAL/SHM。"""
        db_path = Path(path)
        if not db_path.is_file():
            raise FileNotFoundError(f"冻结 SQLite 快照不存在：{db_path}")
        resolved = db_path.resolve()
        sidecars = [f"{resolved.name}{suffix}" for suffix in ("-wal", "-shm") if Path(f"{resolved}{suffix}").exists()]
        if sidecars:
            raise ValueError(
                f"冻结 SQLite 快照存在待合并的 WAL/SHM 侧文件（{', '.join(sidecars)}），"
                "请先执行 PRAGMA wal_checkpoint(TRUNCATE) 并关闭写入连接后再作为只读快照输入"
            )
        uri = f"file:{url_quote(str(resolved), safe='/')}?mode=ro&immutable=1"

        def _connect_readonly() -> sqlite3.Connection:
            conn = sqlite3.connect(uri, uri=True, timeout=15)
            conn.execute("PRAGMA query_only = ON")
            return conn

        return create_engine(
            "sqlite://",
            creator=_connect_readonly,
            poolclass=NullPool,
            hide_parameters=hide_parameters,
        )

    @classmethod
    def create_engine_for_path(cls, path: str | Path, *, hide_parameters: bool = True) -> Engine:
        """创建或复用受限权限的共享 SQLite 引擎，并确保规范表及增量结构仅初始化一次。"""
        with cls._INIT_LOCK:
            db_path, identity, engine = cls._get_or_create_wal_engine_unlocked(
                path,
                hide_parameters=hide_parameters,
            )
            schema_key = (db_path, identity[0], identity[1])
            if schema_key not in cls._SCHEMA_INITIALIZED:
                QuantBase.metadata.create_all(engine)
                cls._migrate_schema(engine)
                cls._SCHEMA_INITIALIZED.add(schema_key)
            return engine
