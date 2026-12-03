"""纯 numpy/scipy 因果 HMM 体制识别模型的防前视泄漏、状态对齐与持久化校验测试。"""

from pathlib import Path

import numpy as np
import pytest

from src.agents.hmm import HMMRegimeAgent


def _make_regime_data(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low_vol = rng.normal(loc=[0.0002, 0.001], scale=[0.0005, 0.0003], size=(40, 2))
    mid_vol = rng.normal(loc=[0.001, 0.004], scale=[0.002, 0.001], size=(40, 2))
    high_vol = rng.normal(loc=[-0.002, 0.012], scale=[0.006, 0.003], size=(40, 2))
    return np.vstack([low_vol, mid_vol, high_vol])


def test_hmm_causal_filter_has_zero_lookahead() -> None:
    obs = _make_regime_data(seed=11)
    agent = HMMRegimeAgent(n_states=3, seed=42).fit(obs)

    states_full = agent.filter_causal(obs)
    obs_mutated_tail = obs.copy()
    obs_mutated_tail[80:] = obs_mutated_tail[80:] * -5.0 + 0.05
    states_mutated = agent.filter_causal(obs_mutated_tail)

    # 修改尾部 40 步不得影响前 80 步中任意一期的因果前向概率
    for idx in range(80):
        assert states_full[idx].state_probs == states_mutated[idx].state_probs
        assert states_full[idx].dominant_state == states_mutated[idx].dominant_state


def test_hmm_save_load_and_checksum_verification(tmp_path: Path) -> None:
    obs = _make_regime_data(seed=21)
    agent = HMMRegimeAgent(n_states=3, seed=42).fit(obs)
    out_dir = tmp_path / "hmm_v1"
    agent.save(out_dir)

    loaded = HMMRegimeAgent.load(out_dir)
    assert loaded.filter_latest(obs).state_probs == agent.filter_latest(obs).state_probs

    # 篡改参数文件必须触发 SHA256 校验失败
    params_path = out_dir / HMMRegimeAgent.PARAMS_NAME
    params_path.write_text(params_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="校验失败"):
        HMMRegimeAgent.load(out_dir)
