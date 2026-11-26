"""Tests for the training-only Mario wrappers."""

import gymnasium as gym
import numpy as np

from mario_ppo.env import make_env
from mario_ppo.wrappers import FlagBonus, NoProgressTruncation


class _TrickEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 4, 3), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, positions, flag=False):
        self.positions = positions
        self.flag = flag
        self.i = 0
        self.original_rewards = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.i = 0
        return np.zeros((4, 4, 3), dtype=np.uint8), {}

    def step(self, action):
        x = self.positions[min(self.i, len(self.positions) - 1)]
        self.i += 1
        reward = np.arange(1, 6, dtype=np.float32)
        self.original_rewards.append(reward.copy())
        info = {"x_pos": x, "flag_get": self.flag}
        return np.zeros((4, 4, 3), dtype=np.uint8), reward, False, False, info


def test_no_progress_truncates_after_max_steps_without_terminating():
    env = NoProgressTruncation(_TrickEnv([10, 10, 10]), max_steps=3)
    env.reset()
    # First observation establishes the initial best_x; the next 3 stagnant steps truncate.
    results = [env.step(0) for _ in range(4)]
    assert [r[3] for r in results] == [False, False, False, True]
    assert all(not r[2] for r in results)


def test_no_progress_does_not_truncate_while_x_increases():
    env = NoProgressTruncation(_TrickEnv([1, 2, 3]), max_steps=2)
    env.reset()
    assert all(not env.step(0)[3] for _ in range(3))


def test_no_progress_counter_restarts_after_x_increases():
    env = NoProgressTruncation(_TrickEnv([1, 1, 2, 2, 2]), max_steps=2)
    env.reset()
    results = [env.step(0) for _ in range(5)]
    assert [r[3] for r in results] == [False, False, False, False, True]


def test_no_progress_reset_clears_counter():
    env = NoProgressTruncation(_TrickEnv([10]), max_steps=2)
    env.reset()
    env.step(0)
    env.step(0)
    env.reset()
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated and not truncated


def test_flag_bonus_adds_to_x_reward_without_mutating_original():
    base = _TrickEnv([1], flag=True)
    env = FlagBonus(base, bonus=5)
    env.reset()
    _, reward, terminated, truncated, _ = env.step(0)
    np.testing.assert_array_equal(reward, [6, 2, 3, 4, 5])
    np.testing.assert_array_equal(base.original_rewards[0], [1, 2, 3, 4, 5])
    assert reward.dtype == np.float32
    assert not terminated and not truncated


def _wrapper_types(env):
    types = []
    while isinstance(env, gym.Wrapper):
        types.append(type(env))
        env = env.env
    return types


def test_make_env_eval_mode_omits_training_trick_wrappers():
    env = make_env(eval_mode=True, max_no_progress_steps=200, flag_bonus=5)
    try:
        types = _wrapper_types(env)
        assert NoProgressTruncation not in types
        assert FlagBonus not in types
    finally:
        env.close()


def test_make_env_without_trick_options_omits_training_trick_wrappers():
    env = make_env(eval_mode=False, normalize_reward=False)
    try:
        types = _wrapper_types(env)
        assert NoProgressTruncation not in types
        assert FlagBonus not in types
    finally:
        env.close()
