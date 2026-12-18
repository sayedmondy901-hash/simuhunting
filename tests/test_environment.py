import os
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
from cyber_env import CyberVulnerabilityEnv

PHASE1 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "phase1"))


def make_env(**kwargs):
    return CyberVulnerabilityEnv(phase1_dir=PHASE1, **kwargs)


def test_spaces_and_observation_shape():
    env = make_env(seed=1)
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert obs.shape == (252,)
    assert env.action_space.n == 31
    assert "ground_truth" not in info and "label" not in info


def test_deterministic_reset():
    env = make_env(seed=12)
    a, _ = env.reset(seed=99)
    b, _ = env.reset(seed=99)
    np.testing.assert_array_equal(a, b)


def test_step_and_budget_termination():
    env = make_env(inspection_budget=2, seed=2)
    env.reset(seed=2)
    _, _, terminated, truncated, _ = env.step(0 * 3 + 2)
    assert not terminated and not truncated
    _, _, terminated, truncated, info = env.step(1 * 3 + 2)
    assert terminated and not truncated
    assert info["remaining_budget"] == 0


def test_no_label_leakage_in_observation_or_info():
    env = make_env(seed=3)
    obs, info = env.reset(seed=3)
    assert obs.shape == (252,)
    assert not any(k in info for k in ("ground_truth", "label", "label_basis", "vuln_id", "case_id"))
    _, _, _, _, info = env.step(0)
    assert not any(k in info for k in ("ground_truth", "label", "label_basis", "vuln_id", "case_id"))


def test_repeated_candidate_is_penalized_without_label_disclosure():
    env = make_env(inspection_budget=3, seed=4)
    env.reset(seed=4)
    env.step(0)
    _, reward, _, _, info = env.step(0)
    assert reward == -0.5
    assert "ground_truth" not in info


def test_end_episode_action():
    env = make_env(seed=5)
    env.reset(seed=5)
    _, _, terminated, truncated, _ = env.step(30)
    assert terminated and not truncated


def test_gymnasium_checker():
    from gymnasium.utils.env_checker import check_env
    env = make_env(seed=6)
    check_env(env, skip_render_check=True)
