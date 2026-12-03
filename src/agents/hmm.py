"""纯 numpy/scipy 对角高斯隐马尔可夫体制识别 Agent（严格因果前向过滤）。

不引入 hmmlearn 等外部依赖：
- 训练期采用 EM（Baum-Welch）拟合对角高斯观测分布与状态转移矩阵；
- 拟合完成后按隐状态波动率均值升序重排状态索引，消除跨周重训的状态编号漂移；
- 推理期严格仅执行 Forward 前向递归，绝不使用全序列 Backward 平滑，杜绝未来信息泄漏。
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

from src.commons.logging import LogManager
from src.contracts.domains.feature import HMMRegimeState

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class HMMRegimeAgent:
    """严格因果前向过滤的黄金市场隐状态体制识别模型。"""

    _VERSION: ClassVar[str] = "hmm_diag_v1"
    _MIN_VAR: ClassVar[float] = 1e-6
    MANIFEST_NAME: ClassVar[str] = "manifest.json"
    PARAMS_NAME: ClassVar[str] = "hmm_params.json"
    CHECKSUM_NAME: ClassVar[str] = "export_checksum.json"

    def __init__(
        self,
        *,
        n_states: int = 3,
        max_iter: int = 40,
        tol: float = 1e-4,
        seed: int = 42,
    ) -> None:
        if not 2 <= n_states <= 5:
            raise ValueError("HMM 隐状态数量须介于 2 与 5 之间")
        self._n_states = n_states
        self._max_iter = max(5, max_iter)
        self._tol = tol
        self._seed = seed
        self._pi: NDArray[np.float64] | None = None
        self._transmat: NDArray[np.float64] | None = None
        self._means: NDArray[np.float64] | None = None
        self._vars: NDArray[np.float64] | None = None
        self._feat_mean: NDArray[np.float64] | None = None
        self._feat_std: NDArray[np.float64] | None = None
        self._n_features: int = 0

    @staticmethod
    def _sha256_file(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _validate_matrix(observations: NDArray[np.float64] | list[list[float]]) -> NDArray[np.float64]:
        arr = np.asarray(observations, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError("HMM 观测矩阵须为二维且至少包含 2 个时间步与 1 个特征")
        if not np.all(np.isfinite(arr)):
            raise ValueError("HMM 观测矩阵不得包含 NaN 或无穷大")
        return arr

    def _standardize(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        assert self._feat_mean is not None
        assert self._feat_std is not None
        return (matrix - self._feat_mean) / self._feat_std

    def _log_emission(self, scaled: NDArray[np.float64]) -> NDArray[np.float64]:
        assert self._means is not None
        assert self._vars is not None
        diff = scaled[:, None, :] - self._means[None, :, :]
        log_det = np.sum(np.log(2.0 * math.pi * self._vars), axis=1)
        quad = np.sum((diff * diff) / self._vars[None, :, :], axis=2)
        return -0.5 * (log_det[None, :] + quad)

    @staticmethod
    def _lse(
        values: NDArray[np.float64],
        *,
        axis: int | None = None,
        keepdims: bool = False,
    ) -> NDArray[np.float64]:
        """对 scipy.special.logsumexp 的确定性数组包装，消除类型联合歧义。"""
        return np.asarray(logsumexp(values, axis=axis, keepdims=keepdims), dtype=np.float64)

    def _forward_log(self, log_emit: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        assert self._pi is not None
        assert self._transmat is not None
        t_len, k = log_emit.shape
        log_pi = np.log(np.clip(self._pi, 1e-12, 1.0))
        log_trans = np.log(np.clip(self._transmat, 1e-12, 1.0))
        log_alpha = np.empty((t_len, k), dtype=np.float64)
        log_scales = np.empty(t_len, dtype=np.float64)

        raw0 = log_pi + log_emit[0]
        c0 = float(self._lse(raw0))
        log_scales[0] = c0
        log_alpha[0] = raw0 - c0

        for t in range(1, t_len):
            pred = self._lse(log_alpha[t - 1][:, None] + log_trans, axis=0)
            raw = pred + log_emit[t]
            ct = float(self._lse(raw))
            log_scales[t] = ct
            log_alpha[t] = raw - ct
        return log_alpha, log_scales

    def _backward_log(self, log_emit: NDArray[np.float64], log_scales: NDArray[np.float64]) -> NDArray[np.float64]:
        assert self._transmat is not None
        t_len, k = log_emit.shape
        log_trans = np.log(np.clip(self._transmat, 1e-12, 1.0))
        log_beta = np.zeros((t_len, k), dtype=np.float64)
        for t in range(t_len - 2, -1, -1):
            next_term = log_trans + log_emit[t + 1][None, :] + log_beta[t + 1][None, :]
            log_beta[t] = self._lse(next_term, axis=1) - log_scales[t + 1]
        return log_beta

    def _align_state_order(self) -> None:
        """按隐状态总体波动尺度（方差范数与绝对均值）升序重排，固定跨周重训后的状态语义。"""
        assert self._pi is not None
        assert self._transmat is not None
        assert self._means is not None
        assert self._vars is not None
        vol_score = np.sum(self._vars, axis=1) + 0.1 * np.sum(np.abs(self._means), axis=1)
        order = np.argsort(vol_score, kind="mergesort")
        self._pi = self._pi[order]
        self._transmat = self._transmat[np.ix_(order, order)]
        self._means = self._means[order]
        self._vars = self._vars[order]

    @property
    def is_fitted(self) -> bool:
        """检查模型是否已完成拟合或加载参数。"""
        return self._pi is not None and self._transmat is not None and self._means is not None

    @property
    def n_states(self) -> int:
        """返回隐状态数量。"""
        return self._n_states

    def fit(self, observations: NDArray[np.float64] | list[list[float]]) -> HMMRegimeAgent:
        """使用 EM 算法拟合对角高斯 HMM 并按波动尺度对齐隐状态编号。"""
        raw = self._validate_matrix(observations)
        t_len, d = raw.shape
        if t_len < self._n_states * 4:
            raise ValueError(f"HMM 拟合样本不足：需要至少 {self._n_states * 4} 条，当前 {t_len} 条")
        logger.info("开始拟合 HMM 状态机 n_states=%d samples=%d dims=%d", self._n_states, t_len, d)
        self._n_features = d
        self._feat_mean = np.mean(raw, axis=0)
        std = np.std(raw, axis=0)
        self._feat_std = np.where(std > 1e-8, std, 1.0)
        scaled = self._standardize(raw)

        rng = np.random.default_rng(self._seed)
        k = self._n_states
        # 按第一特征分位数初始化均值，加速收敛并提升确定性
        quantiles = np.linspace(0.15, 0.85, k)
        order_idx = np.argsort(np.linalg.norm(scaled, axis=1))
        chunks = np.array_split(scaled[order_idx], k)
        self._means = np.vstack([np.mean(chunk, axis=0) for chunk in chunks]) + rng.normal(0.0, 0.02, size=(k, d))
        self._vars = np.vstack([np.maximum(np.var(chunk, axis=0), 0.1) for chunk in chunks])
        self._pi = np.full(k, 1.0 / k, dtype=np.float64)
        self._transmat = np.full((k, k), 0.1 / max(k - 1, 1), dtype=np.float64)
        np.fill_diagonal(self._transmat, 0.9)

        prev_ll = -math.inf
        for _ in range(self._max_iter):
            log_emit = self._log_emission(scaled)
            log_alpha, log_scales = self._forward_log(log_emit)
            ll = float(np.sum(log_scales))
            log_beta = self._backward_log(log_emit, log_scales)

            log_gamma = log_alpha + log_beta
            log_gamma -= self._lse(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)

            log_trans = np.log(np.clip(self._transmat, 1e-12, 1.0))
            xi_sum = np.zeros((k, k), dtype=np.float64)
            for t in range(t_len - 1):
                log_xi = (
                    log_alpha[t][:, None]
                    + log_trans
                    + log_emit[t + 1][None, :]
                    + log_beta[t + 1][None, :]
                    - log_scales[t + 1]
                )
                log_xi -= float(self._lse(log_xi))
                xi_sum += np.exp(log_xi)

            pi_next = np.clip(gamma[0], 1e-6, 1.0)
            self._pi = pi_next / float(np.sum(pi_next))

            row_sums = np.sum(xi_sum, axis=1, keepdims=True)
            trans_next = np.where(row_sums > 1e-12, xi_sum / np.maximum(row_sums, 1e-12), 1.0 / k)
            trans_next = np.clip(trans_next, 1e-6, 1.0)
            self._transmat = trans_next / np.sum(trans_next, axis=1, keepdims=True)

            nk = np.maximum(np.sum(gamma, axis=0), 1e-6)
            means_next = (gamma.T @ scaled) / nk[:, None]
            self._means = means_next
            diff = scaled[:, None, :] - means_next[None, :, :]
            self._vars = np.maximum(np.sum(gamma[:, :, None] * (diff * diff), axis=0) / nk[:, None], self._MIN_VAR)

            if abs(ll - prev_ll) < self._tol:
                break
            prev_ll = ll

        self._align_state_order()
        return self

    def filter_causal(self, observations: NDArray[np.float64] | list[list[float]]) -> list[HMMRegimeState]:
        """严格因果前向过滤：仅依赖 0..t 观测输出每个时点的体制状态，杜绝未来信息泄漏。"""
        if not self.is_fitted:
            raise RuntimeError("HMMRegimeAgent 尚未拟合或加载参数")
        assert self._transmat is not None
        assert self._vars is not None
        raw = self._validate_matrix(observations)
        if raw.shape[1] != self._n_features:
            raise ValueError(f"HMM 特征维度不匹配：期望 {self._n_features}，实际 {raw.shape[1]}")
        scaled = self._standardize(raw)
        log_emit = self._log_emission(scaled)
        log_alpha, _ = self._forward_log(log_emit)
        probs = np.exp(log_alpha)
        probs /= np.sum(probs, axis=1, keepdims=True)

        state_vols = np.sqrt(np.mean(self._vars, axis=1))
        diag_stay = np.diag(self._transmat)

        states: list[HMMRegimeState] = []
        prev_dom: int | None = None
        duration = 0
        for row in probs:
            dom = int(np.argmax(row))
            duration = duration + 1 if dom == prev_dom else 1
            prev_dom = dom
            clipped = np.clip(row, 1e-12, 1.0)
            entropy = float(-np.sum(clipped * np.log(clipped)))
            expected_vol = float(np.dot(row, state_vols))
            stay_prob = float(np.dot(row, diag_stay))
            switch_prob = max(0.0, min(1.0, 1.0 - stay_prob))
            states.append(
                HMMRegimeState(
                    state_probs=[round(float(p), 6) for p in row],
                    dominant_state=dom,
                    expected_vol=round(expected_vol, 6),
                    entropy=round(max(0.0, entropy), 6),
                    switch_prob=round(switch_prob, 6),
                    duration_bars=duration,
                )
            )
        return states

    def filter_latest(self, observations: NDArray[np.float64] | list[list[float]]) -> HMMRegimeState:
        """返回序列最新时点的因果体制状态快照。"""
        return self.filter_causal(observations)[-1]

    @staticmethod
    def to_factor_dict(state: HMMRegimeState, *, prefix: str = "hmm") -> dict[str, float]:
        """将隐状态体制对象展开为统一命名的因子字典。"""
        factors: dict[str, float] = {
            f"{prefix}_expected_vol": state.expected_vol,
            f"{prefix}_entropy": state.entropy,
            f"{prefix}_switch_prob": state.switch_prob,
            f"{prefix}_duration_bars": float(state.duration_bars),
        }
        for idx, prob in enumerate(state.state_probs):
            factors[f"{prefix}_state_{idx}_prob"] = prob
        return factors

    def save(self, model_dir: str | Path, *, metadata: dict[str, Any] | None = None) -> str:
        """持久化 HMM 参数、清单与 SHA256 校验和，返回整体摘要。"""
        if not self.is_fitted:
            raise RuntimeError("未拟合的 HMM 模型不可保存")
        assert self._pi is not None
        assert self._transmat is not None
        assert self._means is not None
        assert self._vars is not None
        assert self._feat_mean is not None
        assert self._feat_std is not None
        directory = Path(model_dir)
        directory.mkdir(parents=True, exist_ok=True)
        params_payload = {
            "version": self._VERSION,
            "n_states": self._n_states,
            "n_features": self._n_features,
            "pi": self._pi.tolist(),
            "transmat": self._transmat.tolist(),
            "means": self._means.tolist(),
            "vars": self._vars.tolist(),
            "feat_mean": self._feat_mean.tolist(),
            "feat_std": self._feat_std.tolist(),
        }
        params_path = directory / self.PARAMS_NAME
        params_path.write_text(json.dumps(params_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        manifest_payload: dict[str, Any] = {
            "version": self._VERSION,
            "family": "hmm",
            "n_states": self._n_states,
            "n_features": self._n_features,
            "serving_compatible": True,
        }
        if metadata:
            manifest_payload.update(metadata)
        manifest_path = directory / self.MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        checksums = {
            self.PARAMS_NAME: self._sha256_file(params_path),
            self.MANIFEST_NAME: self._sha256_file(manifest_path),
        }
        checksum_path = directory / self.CHECKSUM_NAME
        checksum_path.write_text(json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8")
        return hashlib.sha256(json.dumps(checksums, sort_keys=True).encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, model_dir: str | Path) -> HMMRegimeAgent:
        """校验 SHA256 后从目录加载已拟合的 HMM 参数。"""
        directory = Path(model_dir)
        checksum_path = directory / cls.CHECKSUM_NAME
        if not checksum_path.is_file():
            raise ValueError(f"HMM 产物缺少校验文件：{checksum_path}")
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
        for filename, expected in checksums.items():
            target = directory / filename
            if not target.is_file() or cls._sha256_file(target) != expected:
                raise ValueError(f"HMM 产物校验失败：{filename}")
        payload = json.loads((directory / cls.PARAMS_NAME).read_text(encoding="utf-8"))
        agent = cls(n_states=int(payload["n_states"]))
        agent._n_features = int(payload["n_features"])
        agent._pi = np.asarray(payload["pi"], dtype=np.float64)
        agent._transmat = np.asarray(payload["transmat"], dtype=np.float64)
        agent._means = np.asarray(payload["means"], dtype=np.float64)
        agent._vars = np.asarray(payload["vars"], dtype=np.float64)
        agent._feat_mean = np.asarray(payload["feat_mean"], dtype=np.float64)
        agent._feat_std = np.asarray(payload["feat_std"], dtype=np.float64)
        return agent
