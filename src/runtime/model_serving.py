"""运行期模型路由与原子热切换快照。

通过不可变快照（ModelServingSnapshot）与写锁序列化更新，保证并发推理与
模型热切换/回滚期间不会出现主预测器、HMM 与按标的路由指针撕裂。
"""

from collections.abc import Mapping
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType

from src.agents.hmm import HMMRegimeAgent
from src.contracts.domains.feature import NetReturnModelProtocol


@dataclass(frozen=True)
class ModelServingSnapshot:
    """运行期某一发布代次的只读不可变模型路由快照。"""

    generation: int
    primary_model: NetReturnModelProtocol | None
    primary_hmm: HMMRegimeAgent | None
    instrument_models: Mapping[str, NetReturnModelProtocol]
    instrument_hmms: Mapping[str, HMMRegimeAgent]
    instrument_hmm_ids: Mapping[str, str]

    def get_predictor(self, canonical_instrument_id: str) -> NetReturnModelProtocol | None:
        """按规范标的查询该快照下的预测模型。"""
        return self.instrument_models.get(canonical_instrument_id)

    def get_hmm(self, canonical_instrument_id: str) -> HMMRegimeAgent | None:
        """按规范标的查询该快照下的 HMM 模型。"""
        return self.instrument_hmms.get(canonical_instrument_id)

    def get_hmm_id(self, canonical_instrument_id: str) -> str | None:
        """按规范标的查询该快照下的 HMM 模型版本标识。"""
        return self.instrument_hmm_ids.get(canonical_instrument_id)


class ModelServingRouter:
    """线程安全的运行期模型路由器，以不可变快照提供无锁一致读取。"""

    def __init__(
        self,
        *,
        primary_instrument_id: str,
        primary_model: NetReturnModelProtocol | None,
        primary_hmm: HMMRegimeAgent | None,
        instrument_models: dict[str, NetReturnModelProtocol] | None = None,
        instrument_hmms: dict[str, HMMRegimeAgent] | None = None,
        instrument_hmm_ids: dict[str, str] | None = None,
    ) -> None:
        self._lock = RLock()
        self._primary_instrument_id = primary_instrument_id
        self._snapshot = ModelServingSnapshot(
            generation=0,
            primary_model=primary_model,
            primary_hmm=primary_hmm,
            instrument_models=MappingProxyType(dict(instrument_models or {})),
            instrument_hmms=MappingProxyType(dict(instrument_hmms or {})),
            instrument_hmm_ids=MappingProxyType(dict(instrument_hmm_ids or {})),
        )

    def _publish_unlocked(
        self,
        *,
        primary_model: NetReturnModelProtocol | None,
        primary_hmm: HMMRegimeAgent | None,
        instrument_models: dict[str, NetReturnModelProtocol],
        instrument_hmms: dict[str, HMMRegimeAgent],
        instrument_hmm_ids: dict[str, str],
    ) -> ModelServingSnapshot:
        """在持有写锁前提下构造并原子发布新一代不可变快照。"""
        next_snapshot = ModelServingSnapshot(
            generation=self._snapshot.generation + 1,
            primary_model=primary_model,
            primary_hmm=primary_hmm,
            instrument_models=MappingProxyType(instrument_models),
            instrument_hmms=MappingProxyType(instrument_hmms),
            instrument_hmm_ids=MappingProxyType(instrument_hmm_ids),
        )
        self._snapshot = next_snapshot
        return next_snapshot

    @property
    def lock(self) -> RLock:
        """返回用于组合多步热切换与回滚操作的可重入写锁。"""
        return self._lock

    def snapshot(self) -> ModelServingSnapshot:
        """无锁获取当前一致的不可变模型路由快照。"""
        return self._snapshot

    def swap_predictor(
        self,
        canonical_instrument_id: str,
        model: NetReturnModelProtocol,
    ) -> ModelServingSnapshot:
        """原子更新指定标的的预测模型，并在命中主标的时同步更新主预测器指针。"""
        with self._lock:
            cur = self._snapshot
            models = dict(cur.instrument_models)
            models[canonical_instrument_id] = model
            primary_model = model if canonical_instrument_id == self._primary_instrument_id else cur.primary_model
            return self._publish_unlocked(
                primary_model=primary_model,
                primary_hmm=cur.primary_hmm,
                instrument_models=models,
                instrument_hmms=dict(cur.instrument_hmms),
                instrument_hmm_ids=dict(cur.instrument_hmm_ids),
            )

    def swap_hmm(
        self,
        canonical_instrument_id: str,
        hmm_agent: HMMRegimeAgent | None,
        model_id: str | None = None,
    ) -> ModelServingSnapshot:
        """原子更新或清理指定标的的 HMM 体制识别模型与版本标识。"""
        with self._lock:
            cur = self._snapshot
            hmms = dict(cur.instrument_hmms)
            hmm_ids = dict(cur.instrument_hmm_ids)
            if hmm_agent is not None:
                hmms[canonical_instrument_id] = hmm_agent
            else:
                hmms.pop(canonical_instrument_id, None)
            if model_id is not None:
                hmm_ids[canonical_instrument_id] = model_id
            else:
                hmm_ids.pop(canonical_instrument_id, None)
            primary_hmm = hmm_agent if canonical_instrument_id == self._primary_instrument_id else cur.primary_hmm
            return self._publish_unlocked(
                primary_model=cur.primary_model,
                primary_hmm=primary_hmm,
                instrument_models=dict(cur.instrument_models),
                instrument_hmms=hmms,
                instrument_hmm_ids=hmm_ids,
            )

    def restore(self, snapshot: ModelServingSnapshot) -> ModelServingSnapshot:
        """发布失败时原子回滚到指定历史快照内容并递增发布代次。"""
        with self._lock:
            return self._publish_unlocked(
                primary_model=snapshot.primary_model,
                primary_hmm=snapshot.primary_hmm,
                instrument_models=dict(snapshot.instrument_models),
                instrument_hmms=dict(snapshot.instrument_hmms),
                instrument_hmm_ids=dict(snapshot.instrument_hmm_ids),
            )
