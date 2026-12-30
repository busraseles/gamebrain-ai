
import gymnasium as gym
import numpy as np
import pygame
import pytest

from gymnasium.utils.env_checker import check_env

from src.environment import RacingEnv
from src.config import SCREEN_WIDTH, SCREEN_HEIGHT


# ==========================================
# FIXTURE
# ==========================================

@pytest.fixture
def env():
    environment = RacingEnv()

    yield environment

    environment.close()


# ==========================================
# 1. INITIALIZATION
# ==========================================

def test_environment_creation(env):
    assert isinstance(env, gym.Env)


def test_default_render_mode(env):
    assert env.render_mode is None


def test_invalid_render_mode():
    with pytest.raises(ValueError):
        RacingEnv(render_mode="invalid")


def test_invalid_max_steps():
    with pytest.raises(ValueError):
        RacingEnv(max_steps=0)


def test_initial_episode_state(env):
    assert env.episode_finished is True


# ==========================================
# 2. OBSERVATION AND ACTION SPACES
# ==========================================

def test_observation_space_shape(env):
    assert env.observation_space.shape == (10,)


def test_observation_space_dtype(env):
    assert env.observation_space.dtype == np.float32


def test_observation_space_bounds(env):
    assert np.all(env.observation_space.low == 0.0)
    assert np.all(env.observation_space.high == 1.0)


def test_action_space_size(env):
    assert env.action_space.n == 7


# ==========================================
# 3. ACTION DECODING
# ==========================================

@pytest.mark.parametrize(
    "action, expected",
    [
        (0, (False, False, 0)),
        (1, (True, False, 0)),
        (2, (False, True, 0)),
        (3, (False, False, 1)),
        (4, (False, False, -1)),
        (5, (True, False, 1)),
        (6, (True, False, -1)),
    ],
)
def test_action_decoding(env, action, expected):
    assert env.decode_action(action) == expected


def test_invalid_action(env):
    with pytest.raises(ValueError):
        env.decode_action(99)


def test_invalid_step_preserves_state(env):
    env.reset()

    previous_position = env.car.position.copy()

    with pytest.raises(ValueError):
        env.step(99)

    assert env.current_step == 0
    assert env.car.position == previous_position


# ==========================================
# 4. RESET AND EPISODE MANAGEMENT
# ==========================================

def test_reset_observation(env):
    observation, info = env.reset()

    assert observation.shape == (10,)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)


def test_reset_info(env):
    observation, info = env.reset()

    assert info["speed"] == 0.0
    assert info["current_step"] == 0
    assert info["total_reward"] == 0.0
    assert info["lap_count"] == 0
    assert info["checkpoints_passed"] == 0
    assert info["collision"] is False


def test_reset_car_position(env):
    env.reset()

    assert env.car.position == pygame.Vector2(
        env.track.start_position
    )

    assert env.car.angle == env.track.start_angle


def test_reset_clears_episode_state(env):
    env.reset()

    env.step(1)

    env.total_reward = 25.0
    env.checkpoints.total_passed = 2
    env.checkpoints.lap_count = 1
    env.collision = True
    env.episode_finished = True

    env.reset()

    assert env.current_step == 0
    assert env.total_reward == 0.0
    assert env.checkpoints.total_passed == 0
    assert env.checkpoints.lap_count == 0
    assert env.checkpoints.next_checkpoint == 0
    assert env.collision is False
    assert env.episode_finished is False
    assert env.car.speed == 0.0


def test_reset_seed(env):
    observation1, _ = env.reset(seed=42)
    random1 = env.np_random.random()

    observation2, _ = env.reset(seed=42)
    random2 = env.np_random.random()

    np.testing.assert_array_equal(
        observation1,
        observation2
    )

    assert random1 == random2


def test_step_before_reset(env):
    with pytest.raises(gym.error.ResetNeeded):
        env.step(1)


# ==========================================
# 5. STEP AND SIMULATION
# ==========================================

def test_step_return_structure(env):
    env.reset()

    result = env.step(1)

    assert isinstance(result, tuple)
    assert len(result) == 5


def test_step_observation(env):
    env.reset()

    observation, _, _, _, _ = env.step(1)

    assert env.observation_space.contains(observation)


def test_step_increases_counter(env):
    env.reset()

    env.step(1)
    env.step(1)

    assert env.current_step == 2


def test_acceleration_action(env):
    env.reset()

    env.step(1)

    assert env.car.speed > 0.0


def test_braking_action(env):
    env.reset()

    env.car.speed = 100.0

    env.step(2)

    assert env.car.speed < 100.0



def test_normal_step(env):

    env.reset()

    observation, reward, terminated, truncated, info = (
        env.step(1)
    )

    components = info["reward_breakdown"]["components"]

    assert reward == pytest.approx(-0.002995)

    assert reward == pytest.approx(
        sum(components.values())
    )

    assert components["progress_reward"] > 0

    assert not terminated
    assert not truncated


# ==========================================
# 6. REWARD AND TERMINATION
# ==========================================

def test_collision_reward(env):

    env.reset()

    env.car.position = pygame.Vector2(10, 10)

    _, reward, terminated, truncated, info = env.step(0)

    assert reward == -30.0
    assert terminated
    assert info["collision"]

    components = info["reward_breakdown"]["components"]

    assert components["collision_penalty"] == -30.0

    assert all(
        value == 0.0
        for name, value in components.items()
        if name != "collision_penalty"
    )



def test_checkpoint_reward(env):

    env.reset()

    env.car.position = pygame.Vector2(875, 348)
    env.car.angle = 180
    env.car.speed = 180.0

    _, reward, terminated, truncated, info = env.step(1)

    components = info["reward_breakdown"]["components"]

    assert components["checkpoint_reward"] == 10.0

    assert reward == pytest.approx(10.135605)

    assert info["checkpoint_passed"]
    assert info["checkpoints_passed"] == 1

    assert not terminated

def test_lap_completion_reward(env):

    env.reset()

    env.checkpoints.next_checkpoint = 3
    env.checkpoints.total_passed = 3

    env.car.position = pygame.Vector2(498, 125)
    env.car.angle = 270
    env.car.speed = 180.0

    _, reward, terminated, truncated, info = env.step(1)

    components = info["reward_breakdown"]["components"]

    assert components["checkpoint_reward"] == 10.0
    assert components["lap_reward"] == 50.0

    assert reward == pytest.approx(60.135605)

    assert info["lap_completed"]
    assert info["lap_count"] == 1
    assert terminated

def test_reward_accumulation(env):

    env.reset()

    env.car.position = pygame.Vector2(875, 348)
    env.car.angle = 180
    env.car.speed = 180.0

    _, first_reward, _, _, _ = env.step(1)

    assert env.total_reward == pytest.approx(
        first_reward
    )

    env.car.position = pygame.Vector2(10, 10)
    env.car.speed = 0.0

    _, second_reward, _, _, info = env.step(0)

    expected_total = first_reward + second_reward

    assert second_reward == -30.0

    assert env.total_reward == pytest.approx(
        expected_total
    )

    assert info["total_reward"] == pytest.approx(
        expected_total
    )



def test_max_steps_truncation():
    env = RacingEnv(max_steps=1)

    try:
        env.reset()

        _, _, terminated, truncated, _ = env.step(0)

        assert terminated is False
        assert truncated is True
        assert env.episode_finished is True

    finally:
        env.close()


def test_simultaneous_termination_and_truncation():
    env = RacingEnv(max_steps=1)

    try:
        env.reset()

        env.car.position = pygame.Vector2(10, 10)

        _, _, terminated, truncated, _ = env.step(0)

        assert terminated is True
        assert truncated is True

    finally:
        env.close()


def test_step_after_episode_finished(env):
    env.reset()

    env.car.position = pygame.Vector2(10, 10)

    env.step(0)

    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)


# ==========================================
# 7. RENDERING
# ==========================================

def test_headless_rendering(env):
    env.reset()
    env.step(1)

    assert env.screen is None
    assert env.render() is None


def test_rgb_array_shape():
    env = RacingEnv(render_mode="rgb_array")

    try:
        env.reset()

        frame = env.render()

        assert frame.shape == (
            SCREEN_HEIGHT,
            SCREEN_WIDTH,
            3
        )

    finally:
        env.close()


def test_rgb_array_dtype():
    env = RacingEnv(render_mode="rgb_array")

    try:
        env.reset()

        frame = env.render()

        assert frame.dtype == np.uint8

    finally:
        env.close()


def test_close_idempotence(env):
    env.close()
    env.close()

    assert env.screen is None
    assert env.clock is None
    assert env.font is None


# ==========================================
# 8. GYMNASIUM COMPATIBILITY
# ==========================================

def test_gymnasium_environment_checker(env):
    check_env(env, skip_render_check=True)
