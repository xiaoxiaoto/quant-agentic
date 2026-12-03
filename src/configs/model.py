"""机器学习与大模型推理运行配置。"""

from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings


class ModelSettings(BaseSettings):
    """数值预测模型、时序基础模型与新闻风险大模型配置。"""

    lightgbm_model_dir: str | None = None
    predictor_backend: Literal["auto", "lightgbm", "qlib", "timesfm", "kronos", "fusion", "heuristic"] = "auto"
    fusion_model_dir: str | None = None
    fusion_pipeline_preset_reports: tuple[str, ...] = ()
    hmm_enabled: bool = True
    hmm_n_states: int = Field(default=3, ge=2, le=5)
    kronos_oof_sample_count: int = Field(default=12, ge=4, le=100)
    qlib_enabled: bool = False
    qlib_provider_uri: str = "data/qlib_data"
    qlib_external_provider_uri: str | None = None
    qlib_region: str = "cn"
    qlib_model_dir: str | None = None
    qlib_experiment_dir: str = "data/qlib_experiments"
    qlib_au9999_buy_thresh: float = Field(default=0.001, allow_inf_nan=False)
    qlib_au9999_sell_thresh: float = Field(default=-0.0005, allow_inf_nan=False)
    qlib_au9999_trade_unit_grams: float = Field(default=10.0, gt=0.0, allow_inf_nan=False)
    qlib_macro_csv_dir: str | None = None
    timesfm_enabled: bool = True
    timesfm_checkpoint: str = "google/timesfm-3.0-pytorch"
    timesfm_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    timesfm_context_length: int = Field(default=512, ge=32, le=15360)
    timesfm_model_dir: str | None = None
    timesfm_dataset_dir: str = "data/timesfm_datasets"
    timesfm_experiment_dir: str = "data/timesfm_experiments"

    kronos_enabled: bool = False
    kronos_model_name: str = Field(default="NeoQuasar/Kronos-base", min_length=1)
    kronos_model_revision: str | None = None
    kronos_tokenizer_revision: str | None = None
    kronos_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    kronos_context_length: int = Field(default=512, ge=32, le=512)
    kronos_model_dir: str | None = None
    kronos_dataset_dir: str = "data/kronos_datasets"
    kronos_experiment_dir: str = "data/kronos_experiments"

    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("openai_base_url", "OPENAI_BASE_URL", "OPENAI_API_BASE"),
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("openai_model", "OPENAI_MODEL", "OPENAI_MODEL_NAME"),
    )
    openai_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("openai_api_key", "OPENAI_API_KEY"),
    )
    openai_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=300,
        allow_inf_nan=False,
        validation_alias=AliasChoices("openai_timeout_seconds", "OPENAI_TIMEOUT_SECONDS", "OPENAI_TIMEOUT"),
    )

    news_enabled: bool = Field(default=True, validation_alias=AliasChoices("news_enabled", "NEWS_ENABLED"))
    news_sync_enabled: bool = True
    news_sync_interval_seconds: float = Field(default=300.0, ge=30.0, le=3600.0, allow_inf_nan=False)
    news_sync_page_size: int = Field(default=10, ge=1, le=50)

    @field_validator(
        "lightgbm_model_dir",
        "fusion_model_dir",
        "qlib_external_provider_uri",
        "qlib_model_dir",
        "qlib_macro_csv_dir",
        "timesfm_model_dir",
        "kronos_model_dir",
        "kronos_model_revision",
        "kronos_tokenizer_revision",
        mode="before",
    )
    @classmethod
    def _normalize_empty_optional_str(cls, value: object) -> object:
        """将空白字符串环境变量归一化为 None。"""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("fusion_pipeline_preset_reports", mode="before")
    @classmethod
    def _normalize_preset_reports(cls, value: object) -> object:
        """将空白环境变量归一化为空元组并校验每个报告 ID 非空。"""
        if value is None:
            return ()
        if isinstance(value, str) and not value.strip():
            return ()
        return value

    @model_validator(mode="after")
    def _validate_qlib_thresholds(self) -> "ModelSettings":
        """校验默认 Qlib 择时开仓与平仓阈值顺序合法。"""
        if self.qlib_au9999_buy_thresh < self.qlib_au9999_sell_thresh:
            raise ValueError("qlib_au9999_buy_thresh 不得小于 qlib_au9999_sell_thresh")
        return self
